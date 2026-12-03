'use strict';

window.ImagePreview = (() => {
  const dialog = document.querySelector('#image-preview');
  const photo = dialog.querySelector('.preview-photo');
  const overlay = dialog.querySelector('.preview-overlay');
  const surface = dialog.querySelector('.preview-surface');
  const send = dialog.querySelector('.preview-send');
  const undo = dialog.querySelector('.preview-undo');
  const color = dialog.querySelector('[name="ink-color"]');
  const weight = dialog.querySelector('[name="ink-width"]');
  const status = dialog.querySelector('[role="status"]');
  let session, drawing, pointer, frame;

  function controls() {
    send.disabled = !session?.ready || session.sending;
    undo.disabled = !session?.strokes.length || session.sending;
    for (const button of dialog.querySelectorAll('[data-drawing-tool]')) {
      button.setAttribute('aria-pressed', String(button.dataset.drawingTool === session?.tool));
    }
  }
  function draw(ctx, stroke) {
    const w = ctx.canvas.width, h = ctx.canvas.height, points = stroke.points;
    const [x, y] = [points[0].x * w, points[0].y * h];
    const end = points.at(-1), dx = end.x * w - x, dy = end.y * h - y;
    const line = stroke.width * w;
    ctx.lineWidth = line;
    ctx.strokeStyle = ctx.fillStyle = stroke.color;
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.beginPath();
    if (stroke.tool === 'circle') {
      if (Math.hypot(dx, dy) < line) ctx.arc(x, y, line * 3, 0, Math.PI * 2);
      else ctx.ellipse(x + dx / 2, y + dy / 2, Math.abs(dx / 2), Math.abs(dy / 2), 0, 0, Math.PI * 2);
    } else if (stroke.tool === 'arrow') {
      const angle = Math.atan2(dy, dx), length = Math.min(Math.hypot(dx, dy) / 2, line * 4.5);
      ctx.moveTo(x, y); ctx.lineTo(x + dx, y + dy);
      for (const side of [-0.55, 0.55]) {
        ctx.moveTo(x + dx, y + dy);
        ctx.lineTo(x + dx - length * Math.cos(angle + side), y + dy - length * Math.sin(angle + side));
      }
    } else if (points.length === 1) {
      ctx.arc(x, y, line / 2, 0, Math.PI * 2); ctx.fill(); return;
    } else {
      ctx.moveTo(x, y);
      for (const point of points.slice(1)) ctx.lineTo(point.x * w, point.y * h);
    }
    ctx.stroke();
  }
  function paintImage(canvas, strokes) {
    if (canvas.width !== photo.naturalWidth) canvas.width = photo.naturalWidth;
    if (canvas.height !== photo.naturalHeight) canvas.height = photo.naturalHeight;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(photo, 0, 0);
    for (const stroke of strokes) draw(ctx, stroke);
    return ctx;
  }
  function redraw() {
    cancelAnimationFrame(frame);
    frame = null;
    if (!session?.ready || !dialog.open) return;
    // The browser copies or saves the topmost element under the pointer.
    // Leave the source image exposed until a full-size marked bitmap exists.
    if (session.strokes.length || drawing) {
      const ctx = paintImage(overlay, session.strokes);
      if (drawing) draw(ctx, drawing);
      surface.classList.add('has-marks');
    } else if (surface.classList.contains('has-marks')) {
      surface.classList.remove('has-marks');
      overlay.width = overlay.height = 1;
    }
  }

  function point(event) {
    const rect = surface.getBoundingClientRect();
    const clamp = value => Math.max(0, Math.min(1, value));
    return {x: clamp((event.clientX - rect.left) / rect.width), y: clamp((event.clientY - rect.top) / rect.height)};
  }
  function extend(event) {
    const next = point(event), last = drawing.points.at(-1);
    if (last.x === next.x && last.y === next.y) return;
    if (drawing.tool === 'pen') drawing.points.push(next);
    else drawing.points[1] = next;
  }
  surface.onpointerdown = event => {
    if (!session?.ready || session.sending || drawing || event.button !== 0) return;
    pointer = event.pointerId;
    drawing = {tool: session.tool, color: color.value, width: Number(weight.value) / surface.getBoundingClientRect().width,
               points: [point(event)]};
    surface.setPointerCapture(pointer);
    redraw();
  };
  surface.onpointermove = event => {
    if (drawing && event.pointerId === pointer) {
      extend(event);
      if (frame == null) frame = requestAnimationFrame(redraw);
    }
  };
  surface.onpointerup = event => {
    if (!drawing || event.pointerId !== pointer) return;
    extend(event);
    session.strokes.push(drawing);
    drawing = null; pointer = null;
    controls(); redraw();
  };
  surface.onlostpointercapture = surface.onpointercancel = event => {
    if (pointer === event.pointerId) { drawing = null; pointer = null; redraw(); }
  };
  for (const button of dialog.querySelectorAll('[data-drawing-tool]')) {
    button.onclick = () => { if (session) { session.tool = button.dataset.drawingTool; controls(); } };
  }
  undo.onclick = () => { if (session) { session.strokes.pop(); controls(); redraw(); } };
  dialog.addEventListener('keydown', event => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z' && !event.shiftKey) {
      event.preventDefault(); if (!undo.disabled) undo.click();
    }
  });

  function encode(canvas, type, quality) {
    return new Promise((resolve, reject) => canvas.toBlob(blob => {
      if (blob) resolve(blob); else reject(new Error('Could not encode the marked image.'));
    }, type, quality));
  }
  async function attachment(current) {
    if (!current.strokes.length) {
      const original = await (await fetch(current.url)).blob();
      if (['image/png', 'image/jpeg', 'image/webp', 'image/gif'].includes(original.type) && original.size <= 10 * 1024 * 1024)
        return new File([original], current.name, {type: original.type});
    }
    if (photo.naturalWidth * photo.naturalHeight > 20000000)
      throw new Error('This image exceeds the 20-megapixel attachment limit.');
    const canvas = document.createElement('canvas');
    try {
      paintImage(canvas, current.strokes);
      let blob = await encode(canvas, 'image/png');
      for (const quality of [.92, .8]) {
        if (blob.size <= 10 * 1024 * 1024) break;
        blob = await encode(canvas, 'image/webp', quality);
      }
      if (blob.size > 10 * 1024 * 1024) throw new Error('The marked image exceeds the 10 MiB attachment limit.');
      const name = current.name.replace(/\.[a-z0-9]+$/i, '') + (current.strokes.length ? '-marked' : '');
      return new File([blob], name + (blob.type === 'image/webp' ? '.webp' : '.png'), {type: blob.type});
    } finally { canvas.width = canvas.height = 1; }
  }
  send.onclick = async () => {
    const current = session;
    if (!current?.ready || current.sending) return;
    current.sending = true; controls(); status.textContent = '';
    try {
      const file = await attachment(current);
      if (session !== current || !dialog.open) return;
      await current.attach(file);
      if (session === current && dialog.open) { UI.close(dialog); document.querySelector('#chat-prompt').focus(); }
    } catch (error) {
      if (session === current) status.textContent = error.message;
    } finally { if (session === current) { current.sending = false; controls(); } }
  };
  dialog.addEventListener('close', () => {
    if (dialog.open) return;
    session = drawing = pointer = null; cancelAnimationFrame(frame); frame = null;
    surface.classList.remove('has-marks');
    photo.removeAttribute('src'); overlay.width = overlay.height = 1;
  });
  async function open(url, name, attach) {
    if (dialog.open || !url) return;
    const current = {url, name, attach, tool: 'pen', strokes: [], ready: false, sending: false};
    session = current; drawing = pointer = null;
    dialog.querySelector('h2').textContent = name || 'Image preview';
    photo.alt = name; status.textContent = 'Loading image…'; photo.src = url;
    UI.open(dialog); controls();
    try {
      await photo.decode();
      if (session !== current || !dialog.open) return;
      photo.parentElement.style.setProperty('--image-aspect', photo.naturalWidth / photo.naturalHeight);
      current.ready = true; status.textContent = ''; controls(); redraw();
    } catch {
      if (session === current && dialog.open) status.textContent = 'This image could not be opened.';
    }
  }
  return {open};
})();
