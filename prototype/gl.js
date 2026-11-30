// WebGL2 renderer: camera frame -> bent shirt mesh (lit by the room) -> camera pixels that belong in
// front of the shirt (face, hair, bare forearms and hands).

const QUAD_VS = `#version 300 es
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }`;

const VIDEO_FS = `#version 300 es
precision highp float;
uniform sampler2D uVideo;
uniform sampler2D uMask;
uniform vec2 uBuf;
uniform float uDpr;
uniform vec2 uFull;
uniform vec2 uOff;
uniform float uMirror;
uniform int uPass;
uniform vec4 uFore[2];
uniform vec2 uForeR;
uniform vec2 uForeOn;
uniform vec4 uUpper[2];
uniform float uUpperR;
uniform vec4 uNeck;
uniform float uNeckR;
uniform float uMaskOn;
uniform float uDebug;
out vec4 color;
float capsule(vec2 p, vec4 s, float r) {
  vec2 pa = p - s.xy, ba = s.zw - s.xy;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-3), 0.0, 1.0);
  return 1.0 - smoothstep(r - 1.5, r + 1.5, length(pa - ba * h));
}
void main() {
  vec2 p = vec2(gl_FragCoord.x, uBuf.y - gl_FragCoord.y) / uDpr;
  vec2 uv = (p - uOff) / uFull;
  if (uMirror > 0.5) uv.x = 1.0 - uv.x;
  vec3 v = texture(uVideo, uv).rgb;
  if (uPass == 0) { color = vec4(v, 1.0); return; }
  vec2 m = texture(uMask, uv).rg * uMaskOn;
  float excluded = max(max(capsule(p, uUpper[0], uUpperR), capsule(p, uUpper[1], uUpperR)), capsule(p, uNeck, uNeckR));
  float occ = max(m.r, m.g * (1.0 - excluded));
  occ = max(occ, capsule(p, uFore[0], uForeR.x) * uForeOn.x);
  occ = max(occ, capsule(p, uFore[1], uForeR.y) * uForeOn.y);
  vec3 c = uDebug > 0.5 ? mix(v, vec3(0.2, 1.0, 0.45), 0.4) : v;
  color = vec4(c * occ, occ);
}`;

const SHIRT_VS = `#version 300 es
in vec2 aPos;
in vec2 aUV;
in float aShade;
uniform vec2 uView;
out vec2 vUV;
out float vShade;
out vec2 vCss;
void main() {
  vUV = aUV; vShade = aShade; vCss = aPos;
  vec2 c = aPos / uView * 2.0 - 1.0;
  gl_Position = vec4(c.x, -c.y, 0.0, 1.0);
}`;

const SHIRT_FS = `#version 300 es
precision highp float;
uniform sampler2D uShirt;
uniform sampler2D uVideo;
uniform vec2 uFull;
uniform vec2 uOff;
uniform float uMirror;
uniform float uLight;
uniform vec2 uRefUV;
uniform float uOpacity;
in vec2 vUV;
in float vShade;
in vec2 vCss;
out vec4 color;
float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
void main() {
  vec4 t = texture(uShirt, vUV);
  float s = vShade;
  if (uLight > 0.0) {
    vec2 uv = (vCss - uOff) / uFull;
    if (uMirror > 0.5) uv.x = 1.0 - uv.x;
    float here = lum(textureLod(uVideo, uv, 5.0).rgb);
    float ref = lum(textureLod(uVideo, uRefUV, 7.0).rgb);
    s *= mix(1.0, clamp(here / max(ref, 0.04), 0.6, 1.35), uLight);
  }
  color = vec4(t.rgb * s, t.a) * uOpacity;
}`;

function compile(gl, vs, fs) {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  const uniforms = new Proxy({}, { get: (cache, name) => cache[name] ??= gl.getUniformLocation(program, name) });
  return { program, uniforms };
}

function texture(gl, mipmaps) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mipmaps ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
  return t;
}

export function createRenderer(canvas, { preserve = false } = {}) {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: true, premultipliedAlpha: true, preserveDrawingBuffer: preserve });
  if (!gl) throw new Error('WebGL2 is not available');
  const video = compile(gl, QUAD_VS, VIDEO_FS);
  const shirt = compile(gl, SHIRT_VS, SHIRT_FS);

  const quad = gl.createVertexArray();
  gl.bindVertexArray(quad);
  const quadBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const quadPos = gl.getAttribLocation(video.program, 'aPos');
  gl.enableVertexAttribArray(quadPos);
  gl.vertexAttribPointer(quadPos, 2, gl.FLOAT, false, 0, 0);

  const mesh = gl.createVertexArray();
  const posBuffer = gl.createBuffer(), uvBuffer = gl.createBuffer(), shadeBuffer = gl.createBuffer(), indexBuffer = gl.createBuffer();
  let indexCount = 0;

  const videoTex = texture(gl, true);
  const maskTex = texture(gl, false);
  const shirtTex = { new: texture(gl, true), old: texture(gl, true) };
  let size = { w: 1, h: 1, dpr: 1 };
  let videoSize = [0, 0];

  return {
    gl,
    setGrid(grid) {
      gl.bindVertexArray(mesh);
      const bind = (buffer, data, name, n, usage) => {
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, data, usage);
        const loc = gl.getAttribLocation(shirt.program, name);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, n, gl.FLOAT, false, 0, 0);
      };
      bind(posBuffer, new Float32Array(grid.count * 2), 'aPos', 2, gl.DYNAMIC_DRAW);
      bind(uvBuffer, grid.uv, 'aUV', 2, gl.STATIC_DRAW);
      bind(shadeBuffer, new Float32Array(grid.count), 'aShade', 1, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, grid.index, gl.STATIC_DRAW);
      indexCount = grid.index.length;
      gl.bindVertexArray(null);
    },
    setShirt(which, source) {
      gl.bindTexture(gl.TEXTURE_2D, shirtTex[which]);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.generateMipmap(gl.TEXTURE_2D);
    },
    resize(w, h, dpr) {
      size = { w, h, dpr };
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    },
    uploadVideo(source) {
      gl.bindTexture(gl.TEXTURE_2D, videoTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      gl.generateMipmap(gl.TEXTURE_2D);
      videoSize = [source.videoWidth, source.videoHeight];
    },
    uploadMask(width, height, rg) {
      gl.bindTexture(gl.TEXTURE_2D, maskTex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG8, width, height, 0, gl.RG, gl.UNSIGNED_BYTE, rg);
    },
    // scene = { map, shirt: { which, positions, shade, light, opacity, refUV } | null, occluders | null, debug }
    draw(scene) {
      const { map } = scene;
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.disable(gl.BLEND);
      gl.useProgram(video.program);
      const u = video.uniforms;
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, videoTex); gl.uniform1i(u.uVideo, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, maskTex); gl.uniform1i(u.uMask, 1);
      gl.uniform2f(u.uBuf, canvas.width, canvas.height);
      gl.uniform1f(u.uDpr, size.dpr);
      gl.uniform2f(u.uFull, map.fullW, map.fullH);
      gl.uniform2f(u.uOff, map.offX, map.offY);
      gl.uniform1f(u.uMirror, map.mirror ? 1 : 0);
      gl.uniform1i(u.uPass, 0);
      gl.bindVertexArray(quad);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      if (scene.shirt) {
        const s = scene.shirt;
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.useProgram(shirt.program);
        const su = shirt.uniforms;
        gl.bindVertexArray(mesh);
        gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, s.positions);
        gl.bindBuffer(gl.ARRAY_BUFFER, shadeBuffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, s.shade);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, shirtTex[s.which]); gl.uniform1i(su.uShirt, 0);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, videoTex); gl.uniform1i(su.uVideo, 1);
        gl.uniform2f(su.uView, size.w, size.h);
        gl.uniform2f(su.uFull, map.fullW, map.fullH);
        gl.uniform2f(su.uOff, map.offX, map.offY);
        gl.uniform1f(su.uMirror, map.mirror ? 1 : 0);
        gl.uniform1f(su.uLight, s.light);
        gl.uniform2f(su.uRefUV, s.refUV[0], s.refUV[1]);
        gl.uniform1f(su.uOpacity, s.opacity);
        gl.drawElements(gl.TRIANGLES, indexCount, gl.UNSIGNED_SHORT, 0);

        if (scene.occluders) {
          const o = scene.occluders;
          gl.useProgram(video.program);
          gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, videoTex);
          gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, maskTex);
          gl.uniform1i(u.uPass, 1);
          gl.uniform4fv(u.uFore, [...o.fore[0], ...o.fore[1]]);
          gl.uniform2f(u.uForeR, o.foreR[0], o.foreR[1]);
          gl.uniform2f(u.uForeOn, o.foreOn[0], o.foreOn[1]);
          gl.uniform4fv(u.uUpper, [...o.upper[0], ...o.upper[1]]);
          gl.uniform1f(u.uUpperR, o.upperR);
          gl.uniform4fv(u.uNeck, o.neck);
          gl.uniform1f(u.uNeckR, o.neckR);
          gl.uniform1f(u.uMaskOn, o.maskOn ? 1 : 0);
          gl.uniform1f(u.uDebug, scene.debug ? 1 : 0);
          gl.bindVertexArray(quad);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        }
      }
      gl.bindVertexArray(null);
    },
    videoSize: () => videoSize,
  };
}
