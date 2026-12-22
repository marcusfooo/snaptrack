import * as ort from "./ort.wasm.min.js";

// A dedicated Worker. Only static assets from this directory are ever fetched.
const base = new URL("./", self.location.href).href;
ort.env.wasm.wasmPaths = base;
ort.env.wasm.numThreads = 1;
ort.env.logLevel = "error";
const options = { executionProviders: ["wasm"], enableMemPattern: false };
let sessions;
async function models() {
  if (sessions) return sessions;
  const response = await fetch(base + "charset.json", {
    mode: "same-origin",
    redirect: "error",
  });
  if (!response.ok) throw Error();
  const chars = await response.json();
  if (!Array.isArray(chars) || chars[0] !== "" || chars.at(-1) !== " ")
    throw Error();
  const det = await ort.InferenceSession.create(base + "det.onnx", options);
  try {
    const rec = await ort.InferenceSession.create(base + "rec.onnx", options);
    sessions = { det, rec, chars };
    return sessions;
  } catch (error) {
    await det.release();
    throw error;
  }
}

function sizeOK(w, h) {
  return Math.min(w, h) >= 16 && Math.max(w, h) <= 8192 && w * h <= 20_000_000;
}

// Check encoded dimensions before asking the browser to allocate the bitmap.
async function acceptable(file) {
  if (!(file instanceof Blob) || file.size < 24 || file.size > 10 * 1024 * 1024)
    return false;
  const d = new DataView(await file.arrayBuffer());
  if (
    file.type === "image/png" &&
    d.getUint32(0) === 0x89504e47 &&
    d.getUint32(4) === 0x0d0a1a0a &&
    d.getUint32(12) === 0x49484452
  )
    return sizeOK(d.getUint32(16), d.getUint32(20));
  if (
    file.type === "image/webp" &&
    d.getUint32(0) === 0x52494646 &&
    d.getUint32(8) === 0x57454250
  ) {
    switch (d.getUint32(12)) {
      case 0x56503858: // VP8X
        return (
          !(d.getUint8(20) & 2) &&
          sizeOK(
            (d.getUint32(24, true) & 0xffffff) + 1,
            (d.getUint32(26, true) >>> 8) + 1,
          )
        );
      case 0x5650384c: {
        // VP8L
        const bits = d.getUint32(21, true);
        return sizeOK((bits & 16383) + 1, ((bits >>> 14) & 16383) + 1);
      }
      case 0x56503820: // VP8
        return sizeOK(
          d.getUint16(26, true) & 16383,
          d.getUint16(28, true) & 16383,
        );
    }
  }
  if (file.type === "image/jpeg" && d.getUint16(0) === 0xffd8) {
    let i = 2;
    while (i < d.byteLength && d.getUint8(i++) === 0xff) {
      while (d.getUint8(i) === 0xff) i++;
      const tag = d.getUint8(i++);
      const length = d.getUint16(i);
      if (length < 2 || tag === 0xda || tag === 0xd9) return false;
      if (tag >= 0xc0 && tag <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(tag))
        return sizeOK(d.getUint16(i + 5), d.getUint16(i + 3));
      i += length;
    }
  }
  return false;
}

function surface(w, h) {
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext("2d", {
    alpha: false,
    willReadFrequently: true,
  });
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, w, h);
  return ctx;
}

// Both RapidOCR 1.4.4 models expect planar BGR channels scaled to [-1, 1].
// Recognition batches use right padding with normalized zeros.
function pixels(ctx, w, h, dst, index = 0, stride = w) {
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const plane = h * stride;
  for (let i = 0, y = 0; y < h; y++) {
    let j = index * 3 * plane + y * stride;
    for (let x = 0; x < w; x++, i += 4, j++) {
      dst[j] = rgba[i + 2] / 127.5 - 1;
      dst[j + plane] = rgba[i + 1] / 127.5 - 1;
      dst[j + 2 * plane] = rgba[i] / 127.5 - 1;
    }
  }
}

async function infer(session, values, shape, consume) {
  const tensor = new ort.Tensor("float32", values, shape);
  const name = session.outputNames[0];
  let output;
  try {
    output = (await session.run({ [session.inputNames[0]]: tensor }, [name]))[
      name
    ];
    return consume(output.data, output.dims);
  } finally {
    output?.dispose();
    tensor.dispose();
  }
}

// Dilation joins neighboring letters. Flood-fill on a zero-bordered mask
// avoids wrapping the right edge of one line onto the left of the next.
function components(prob, w, h) {
  const pitch = w + 2;
  const mask = new Uint8Array(pitch * (h + 2));
  const queue = new Int32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (prob[y * w + x] < 0.3) continue;
      const i = (y + 1) * pitch + x + 1;
      mask[i] = 1;
      if (x + 1 < w) mask[i + 1] = 1;
      if (y + 1 < h) {
        mask[i + pitch] = 1;
        if (x + 1 < w) mask[i + pitch + 1] = 1;
      }
    }
  }
  const neighbors = [
    -pitch - 1,
    -pitch,
    -pitch + 1,
    -1,
    1,
    pitch - 1,
    pitch,
    pitch + 1,
  ];
  const regions = [];
  for (let start = pitch; start < mask.length; start++) {
    if (!mask[start]) continue;
    mask[start] = 0;
    queue[0] = start;
    let count = 1,
      left = w,
      right = 0,
      top = h,
      bottom = 0;
    let sum = 0,
      sx = 0,
      sy = 0,
      xx = 0,
      xy = 0;
    for (let head = 0; head < count; head++) {
      const p = queue[head];
      const x = (p % pitch) - 1,
        y = Math.floor(p / pitch) - 1;
      left = Math.min(left, x);
      right = Math.max(right, x);
      top = Math.min(top, y);
      bottom = Math.max(bottom, y);
      sx += x;
      sy += y;
      xx += x * x;
      xy += x * y;
      sum += prob[y * w + x];
      for (const offset of neighbors) {
        const j = p + offset;
        if (mask[j]) {
          mask[j] = 0;
          queue[count++] = j;
        }
      }
    }
    const width = right - left + 1;
    if (width < 3 || bottom - top < 2 || sum < 7 || sum / count < 0.42)
      continue;
    // Estimate mild camera tilt on long words before expanding the text core.
    const slope =
      width > 2 * (bottom - top + 1)
        ? Math.max(
            -0.2,
            Math.min(0.2, (xy * count - sx * sy) / (xx * count - sx * sx)),
          )
        : 0;
    const center = (left + right) / 2;
    if (slope) {
      top = h;
      bottom = 0;
      for (let i = 0; i < count; i++) {
        const x = (queue[i] % pitch) - 1;
        const y = Math.floor(queue[i] / pitch) - 1 - slope * (x - center);
        top = Math.min(top, y);
        bottom = Math.max(bottom, y);
      }
    }
    const height = bottom - top + 1;
    if (height > 3.5 * width || sum / (width * height) < 0.31) continue;
    const pad = (0.8 * width * height) / (width + height);
    const region = {
      x: left - pad,
      y: top - pad,
      w: width + 2 * pad,
      h: height + 2 * pad,
      slope,
    };
    region.width = Math.min(1024, Math.ceil((48 * region.w) / region.h));
    regions.push(region);
    // Avoid posting an incomplete receipt on excessively noisy inputs.
    if (regions.length > 320) throw Error();
  }
  return regions;
}

function decode(data, offset, steps, chars) {
  let previous = 0,
    score = 0,
    count = 0,
    text = "";
  for (let t = 0; t < steps; t++, offset += chars.length) {
    let best = 0;
    for (let j = 1; j < chars.length; j++)
      if (data[offset + j] > data[offset + best]) best = j;
    if (best !== 0 && best !== previous) {
      score += data[offset + best];
      count++;
      text += chars[best];
    }
    previous = best;
  }
  return count && score / count >= 0.5 ? text.trim() : "";
}

// Put price and description centres on a common baseline. Only deskew the
// page when several independently detected wide labels agree on its tilt.
function pageSlope(boxes) {
  const slopes = boxes
    .filter((b) => b.w >= 2.75 * b.h)
    .map((b) => b.slope)
    .sort((a, b) => a - b);
  if (slopes.length < 3) return 0;
  const mid = slopes[Math.floor(slopes.length / 2)];
  const agreeing = slopes.filter((s) => Math.abs(s - mid) <= 0.025);
  return Math.abs(mid) >= 0.012 &&
    agreeing.length >= Math.max(3, slopes.length * 0.6)
    ? mid
    : 0;
}

async function read(image, { det, rec, chars }) {
  const scale = Math.min(
    1.5,
    1728 / Math.max(image.width, image.height),
    Math.sqrt(760000 / (image.width * image.height)),
  );
  const dim = (n) => Math.max(32, Math.round((n * scale) / 32) * 32);
  const w = dim(image.width),
    h = dim(image.height);
  const ctx = surface(w, h);
  const values = new Float32Array(w * h * 3);
  ctx.drawImage(image, 0, 0, w, h);
  pixels(ctx, w, h, values);
  ctx.canvas.width = 1;
  const boxes = await infer(det, values, [1, 3, h, w], (data, dims) => {
    if (dims[2] !== h || dims[3] !== w) throw Error();
    return components(data, w, h);
  });
  const tilt = pageSlope(boxes);
  boxes.sort((a, b) => a.width - b.width);
  const crop = surface(1024, 48);
  const out = [];
  for (let offset = 0; offset < boxes.length; offset += 4) {
    const batch = boxes.slice(offset, offset + 4);
    const stride = Math.max(320, Math.ceil(batch.at(-1).width / 32) * 32);
    const inputs = new Float32Array(batch.length * 3 * 48 * stride);
    batch.forEach((box, index) => {
      const sx = box.width / box.w,
        sy = 48 / box.h;
      const center = box.x + box.w / 2;
      crop.resetTransform();
      crop.fillRect(0, 0, box.width, 48);
      crop.setTransform(
        sx,
        -box.slope * sy,
        0,
        sy,
        -box.x * sx,
        (box.slope * center - box.y) * sy,
      );
      crop.drawImage(image, 0, 0, w, h);
      pixels(crop, box.width, 48, inputs, index, stride);
    });
    await infer(rec, inputs, [batch.length, 3, 48, stride], (data, dims) => {
      const [n, steps, size] = dims;
      if (size !== chars.length || n !== batch.length) throw Error();
      batch.forEach((box, index) => {
        const text = decode(data, index * steps * size, steps, chars);
        if (!text) return;
        const x = box.x + tilt * (box.y + box.h / 2 - h / 2);
        const y = box.y - tilt * (box.x + box.w / 2 - w / 2);
        out.push({
          x: Math.max(0, (x * image.width) / w),
          y: Math.max(0, (y * image.height) / h),
          h: (box.h * image.height) / h,
          text,
        });
      });
    });
  }
  crop.canvas.width = 1;
  return out.sort((a, b) => a.y - b.y || a.x - b.x);
}

let busy = false;
self.onmessage = async ({ data }) => {
  if (busy) return self.postMessage(null);
  busy = true;
  let bitmap,
    result = null;
  try {
    if (await acceptable(data)) {
      bitmap = await createImageBitmap(data);
      if (sizeOK(bitmap.width, bitmap.height))
        result = await read(bitmap, await models());
    }
  } catch {
    // Fail closed without exposing or logging the file, text or model inputs.
  } finally {
    bitmap?.close();
    busy = false;
    self.postMessage(result);
  }
};
