// Shirt colour + print compositing. prepareArtwork() and the body of makePrintedTexture() are copied
// from boutique-photo-template.html so colour, print size and placement match the shop exactly.
import { SHIRT } from './garment.js';

export const PALETTES = {
  Charcoal: null,
  Ivory: [218, 194, 158],
  'Brick red': [145, 69, 55],
  Olive: [92, 92, 62],
  'Slate blue': [84, 101, 122],
};

export function prepareArtwork(art) {
  const canvas = document.createElement('canvas');
  const scale = Math.min(1, 720 / Math.max(art.naturalWidth, art.naturalHeight));
  canvas.width = Math.max(1, Math.round(art.naturalWidth * scale));
  canvas.height = Math.max(1, Math.round(art.naturalHeight * scale));
  const context = canvas.getContext('2d', { willReadFrequently: true });
  const {width, height} = canvas;
  context.drawImage(art, 0, 0, width, height);
  const pixels = context.getImageData(0, 0, width, height);
  const data = pixels.data;
  const corners = [0, width - 1, width * (height - 1), width * height - 1].map(i => i * 4);
  if (corners.some(i => data[i + 3] < 245)) return canvas;
  const near = (a, b, limit) => Math.max(
    Math.abs(data[a] - data[b]), Math.abs(data[a + 1] - data[b + 1]), Math.abs(data[a + 2] - data[b + 2])
  ) <= limit;
  const sample = corners.find(a => corners.filter(b => near(a, b, 11)).length >= 3);
  if (sample === undefined) return canvas;
  const queue = new Uint32Array(width * height);
  let end = 0;
  const enqueue = index => {
    const offset = index * 4;
    if (!data[offset + 3] || !near(offset, sample, 28)) return;
    data[offset + 3] = 0;
    queue[end++] = index;
  };
  for (let x = 0; x < width; x++) {
    enqueue(x);
    enqueue(x + width * (height - 1));
  }
  for (let y = 1; y < height - 1; y++) {
    enqueue(y * width);
    enqueue(y * width + width - 1);
  }
  for (let cursor = 0; cursor < end; cursor++) {
    const index = queue[cursor];
    if (index % width > 0) enqueue(index - 1);
    if (index % width < width - 1) enqueue(index + 1);
    if (index >= width) enqueue(index - width);
    if (index < width * (height - 1)) enqueue(index + width);
  }
  if (end > 0 && end < width * height) context.putImageData(pixels, 0, 0);
  return canvas;
}

// Returns { canvas, print: {x, y, w, h} | null } in shirt pixels.
export function makePrintedTexture(shirtTexture, palette, art) {
  const image = document.createElement('canvas');
  const width = image.width = shirtTexture.naturalWidth;
  image.height = shirtTexture.naturalHeight;
  const context = image.getContext('2d', { willReadFrequently: true });
  context.drawImage(shirtTexture, 0, 0);
  if (palette) {
    const cloth = context.getImageData(0, 0, width, image.height);
    const data = cloth.data;
    for (let offset = 0; offset < data.length; offset += 4) {
      if (!data[offset + 3]) continue;
      const light = (data[offset] * .21 + data[offset + 1] * .72 + data[offset + 2] * .07 - 60) * .9;
      for (let channel = 0; channel < 3; channel++) data[offset + channel] = palette[channel] + light;
    }
    context.putImageData(cloth, 0, 0);
  }
  if (!art) return { canvas: image, print: null };

  const artWidth = art.naturalWidth || art.width;
  const artHeight = art.naturalHeight || art.height;
  const scale = Math.min(width * .53 / artWidth, image.height * .57 / artHeight);
  const print = document.createElement('canvas');
  print.width = Math.max(1, Math.round(artWidth * scale));
  print.height = Math.max(1, Math.round(artHeight * scale));
  const x = Math.round((width - print.width) / 2);
  const y = Math.round(image.height * .18);
  const ink = print.getContext('2d', { willReadFrequently: true });
  ink.drawImage(art, 0, 0, print.width, print.height);
  const pixels = ink.getImageData(0, 0, print.width, print.height);
  const cloth = context.getImageData(x, y, print.width, print.height).data;
  for (let offset = 0; offset < pixels.data.length; offset += 4) {
    if (!pixels.data[offset + 3]) continue;
    const light = cloth[offset] * .21 + cloth[offset + 1] * .72 + cloth[offset + 2] * .07;
    const shade = Math.min(1.06, .62 + light / 180);
    for (let channel = 0; channel < 3; channel++) pixels.data[offset + channel] *= shade;
    pixels.data[offset + 3] *= cloth[offset + 3] / 255;
  }
  ink.putImageData(pixels, 0, 0);
  context.drawImage(print, x, y);
  return { canvas: image, print: { x, y, w: print.width, h: print.height } };
}

// 8 x 8 checkerboard with a frame: makes stretching and bending easy to measure.
export function checkerArt() {
  const c = document.createElement('canvas');
  c.width = c.height = 640;
  const g = c.getContext('2d');
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      g.fillStyle = (x + y) % 2 ? '#f4f1ea' : '#e0452b';
      g.fillRect(x * 80, y * 80, 80, 80);
    }
  }
  g.lineWidth = 6;
  g.strokeStyle = '#ffd23f';
  g.strokeRect(3, 3, 634, 634);
  return c;
}

// Worn version of a shirt texture: neck opening cut out (your neck shows through instead of the inside
// back collar) and the reddish cut-out fringe neutralised. The print is not touched.
export function wornTexture(source) {
  const canvas = document.createElement('canvas');
  canvas.width = source.width;
  canvas.height = source.height;
  const g = canvas.getContext('2d', { willReadFrequently: true });
  g.drawImage(source, 0, 0);
  const image = g.getImageData(0, 0, canvas.width, canvas.height);
  const d = image.data;
  const { cx, cy, rx, ry } = SHIRT.neck;
  for (let y = 0; y < Math.min(canvas.height, cy + ry + 6); y++) {
    for (let x = Math.max(0, cx - rx - 6); x < Math.min(canvas.width, cx + rx + 6); x++) {
      const e = Math.hypot((x - cx) / rx, (y - cy) / ry);
      const keep = Math.min(1, Math.max(0, ((e - 1) * ry + 2) / 4));
      d[(y * canvas.width + x) * 4 + 3] *= keep;
    }
  }
  for (let i = 0; i < d.length; i += 4) {
    const alpha = d[i + 3];
    if (!alpha || alpha > 235) continue;
    const lum = d[i] * .3 + d[i + 1] * .59 + d[i + 2] * .11;
    for (let c = 0; c < 3; c++) d[i + c] = lum * .85;
  }
  g.putImageData(image, 0, 0);
  return canvas;
}
