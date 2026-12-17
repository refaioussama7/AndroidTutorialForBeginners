"""Hush After Dark - one-command production build.

  python src/build.py                      # 1080p30, 120 s master loop, 2 h final, preview, thumbnail
  python src/build.py --width 3840 --height 2160   # 4K UHD
  python src/build.py --hours 8            # any length; built by stream-copying the seamless loop

Outputs (in ./output):
  master_loop.mp4   seamless 120 s loop (video + seamless audio loop)
  final_2h.mp4      the YouTube upload (title card, subscribe animation, non-repeating audio)
  preview_30s.mp4   30-second preview
  thumbnail.jpg     1280x720 YouTube thumbnail
  qc_report.txt     loop-seam and loudness checks
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import multiprocessing as mp

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402


def find_ffmpeg():
    for c in (os.environ.get('FFMPEG'), os.path.join(ROOT, 'tools', 'ffmpeg', 'bin', 'ffmpeg.exe'),
              os.path.join(ROOT, 'tools', 'ffmpeg', 'bin', 'ffmpeg'), shutil.which('ffmpeg')):
        if c and os.path.exists(c):
            return c
    sys.exit('ffmpeg not found. Install it (https://ffmpeg.org) or run RENDER_WINDOWS.bat which downloads it.')


FF = None
X264 = ['-c:v', 'libx264', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-profile:v', 'high',
        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']


def video_encoder(path, W, H, fps, crf, gop):
    cmd = [FF, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
           '-r', str(fps), '-i', '-', '-vf', 'scale=out_color_matrix=bt709:out_range=tv'] + X264 + \
          ['-crf', str(crf), '-g', str(gop), '-keyint_min', str(gop), '-sc_threshold', '0', '-bf', '2',
           '-x264-params', 'open-gop=0', '-an', path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


# ------------------------------------------------------------------ workers
_R = None
_O = None


def _init(W, H, fps, loop_s):
    global _R, _O
    import cv2
    cv2.setNumThreads(1)
    from frames import Renderer
    from overlay import Overlay
    _R = Renderer(W, H, fps, loop_s, log=lambda *a: None)
    _O = Overlay(W, H)


def _work(args):
    f, intro_frames = args
    im = _R.render(f)
    ov = _O.apply(im, f / _R.fps) if f < intro_frames else None
    return f, im.tobytes(), (ov.tobytes() if ov is not None else None)


def _audio_job(path, seconds, seed):
    import audio
    cmd = [find_ffmpeg(), '-hide_banner', '-loglevel', 'error', '-y', '-f', 's16le', '-ar', '48000', '-ac', '2', '-i', '-',
           '-c:a', 'aac', '-b:a', '256k', path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    audio.render_stream(p.stdin.write, seconds, seed=seed, log=lambda *a: None)
    p.stdin.close()
    p.wait()


def run(cmd):
    print('  $', ' '.join(str(c) for c in cmd[:6]), '...')
    subprocess.run(cmd, check=True)


def main():
    global FF
    ap = argparse.ArgumentParser()
    ap.add_argument('--width', type=int, default=1920)
    ap.add_argument('--height', type=int, default=1080)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--loop-seconds', type=int, default=120)
    ap.add_argument('--hours', type=float, default=2.0)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument('--crf', type=int, default=21)
    ap.add_argument('--out', default=os.path.join(ROOT, 'output'))
    ap.add_argument('--audio-seed', type=int, default=2024)
    ap.add_argument('--skip-final', action='store_true', help='only build master loop, preview and thumbnail')
    a = ap.parse_args()
    FF = find_ffmpeg()
    os.makedirs(a.out, exist_ok=True)
    W, H, fps, L = a.width, a.height, a.fps, a.loop_seconds
    LF = L * fps
    intro_s = 25
    intro_frames = intro_s * fps
    gop = 2 * fps
    total_s = int(round(a.hours * 3600))
    tmp = os.path.join(a.out, 'parts')
    os.makedirs(tmp, exist_ok=True)
    t_start = time.time()
    print(f'Hush After Dark build: {W}x{H} @{fps}fps, loop {L}s, final {total_s / 3600:.2f} h, {a.workers} workers')

    # 1) long non-repeating soundtrack in the background
    audio_path = os.path.join(tmp, f'audio_{total_s}s.m4a')
    aproc = None
    if not a.skip_final:
        aproc = mp.get_context('spawn').Process(target=_audio_job, args=(audio_path, total_s + 1, a.audio_seed))
        aproc.start()

    # 2) render the master loop once; frames < 25 s also get the branded version
    enc_loop = video_encoder(os.path.join(tmp, 'loop_v.mp4'), W, H, fps, a.crf, gop)
    enc_intro = video_encoder(os.path.join(tmp, 'intro_v.mp4'), W, H, fps, a.crf, gop)
    enc_tail = video_encoder(os.path.join(tmp, 'tail_v.mp4'), W, H, fps, a.crf, gop)
    first = last = None
    diffs = []
    prev = None
    with mp.get_context('spawn').Pool(a.workers, initializer=_init, initargs=(W, H, fps, L)) as pool:
        t0 = time.time()
        for i, (f, raw, ov) in enumerate(pool.imap(_work, ((f, intro_frames) for f in range(LF)), chunksize=2)):
            enc_loop.stdin.write(raw)
            if f < intro_frames:
                enc_intro.stdin.write(ov)
            else:
                enc_tail.stdin.write(raw)
            cur = np.frombuffer(raw, np.uint8)[::97].astype(np.int16)
            if prev is not None and f % 15 == 0:
                diffs.append(np.abs(cur - prev).mean())
            if f == 0:
                first = cur
            if f == LF - 1:
                last = cur
            prev = cur
            if f % 150 == 0 and f:
                el = time.time() - t0
                print(f'  frame {f}/{LF}  {el / f:.2f}s/frame  eta {el / f * (LF - f) / 60:.1f} min', flush=True)
    for e in (enc_loop, enc_intro, enc_tail):
        e.stdin.close()
        e.wait()
    seam = float(np.abs(first - last).mean())
    typical = float(np.median(diffs))

    # 3) seamless loop audio + master loop file
    import audio
    la = audio.render_loop_audio(L)
    la_raw = os.path.join(tmp, 'loop_a.raw')
    (np.clip(la, -1, 1) * 32767).astype('<i2').tofile(la_raw)
    run([FF, '-hide_banner', '-loglevel', 'error', '-y', '-i', os.path.join(tmp, 'loop_v.mp4'), '-f', 's16le', '-ar', '48000',
         '-ac', '2', '-i', la_raw, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k',
         '-shortest', '-movflags', '+faststart', os.path.join(a.out, 'master_loop.mp4')])
    a_seam = float(np.abs(la[0] - la[-1]).mean())
    a_typ = float(np.abs(np.diff(la[:48000], axis=0)).mean())

    # 4) final long video: intro + tail + loop x N  (stream copy, no re-encode)
    if not a.skip_final:
        n_loops = int(np.ceil((total_s - L) / L))
        lst = os.path.join(tmp, 'concat.txt')
        with open(lst, 'w') as fh:
            fh.write("file 'intro_v.mp4'\nfile 'tail_v.mp4'\n")
            for _ in range(n_loops):
                fh.write("file 'loop_v.mp4'\n")
        aproc.join()
        final = os.path.join(a.out, f'final_{a.hours:g}h.mp4')
        run([FF, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-i', audio_path,
             '-map', '0:v', '-map', '1:a', '-c', 'copy', '-t', str(total_s), '-movflags', '+faststart', final])
        src_preview = final
    else:
        # quick preview source: intro + tail with loop audio
        lst = os.path.join(tmp, 'concat_preview.txt')
        with open(lst, 'w') as fh:
            fh.write("file 'intro_v.mp4'\nfile 'tail_v.mp4'\n")
        pv = os.path.join(tmp, 'preview_src.mp4')
        run([FF, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-f', 's16le', '-ar', '48000',
             '-ac', '2', '-i', la_raw, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-shortest', pv])
        src_preview = pv

    # 5) 30 s preview (title card + subscribe animation + 10 s of atmosphere)
    run([FF, '-hide_banner', '-loglevel', 'error', '-y', '-i', src_preview, '-t', '30', '-af', 'afade=t=out:st=27.5:d=2.5',
         '-vf', 'fade=t=out:st=28.5:d=1.5'] + X264 + ['-crf', '18', '-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart',
                                                    os.path.join(a.out, 'preview_30s.mp4')])

    # 6) thumbnail
    import thumbnail
    thumbnail.make(os.path.join(a.out, 'thumbnail.jpg'))

    # 7) QC report
    rep = [f'Loop video seam: mean |frame(last) - frame(first)| = {seam:.2f} (typical frame-to-frame change {typical:.2f})',
           f'Loop audio seam: |x[end]-x[0]| = {a_seam:.5f} (typical sample step {a_typ:.5f})']
    for name in sorted(os.listdir(a.out)):
        if name.endswith('.mp4'):
            p = os.path.join(a.out, name)
            r = subprocess.run([os.path.join(os.path.dirname(FF), os.path.basename(FF).replace('ffmpeg', 'ffprobe')), '-v', 'error', '-show_entries', 'format=duration,size',
                                '-of', 'default=nw=1', p], capture_output=True, text=True)
            rep.append(f'{name}: ' + r.stdout.replace('\n', ' '))
    if not a.skip_final:
        r = subprocess.run([FF, '-hide_banner', '-nostats', '-t', '600', '-i', audio_path, '-af', 'ebur128=peak=true',
                            '-f', 'null', '-'], capture_output=True, text=True)
        tail = [ln.strip() for ln in r.stderr.splitlines() if ln.strip().startswith(('I:', 'LRA:', 'Peak:'))]
        rep.append('Audio (first 10 min) loudness: ' + ' | '.join(tail[-3:]))
    rep.append(f'Total build time: {(time.time() - t_start) / 60:.1f} min')
    with open(os.path.join(a.out, 'qc_report.txt'), 'w') as fh:
        fh.write('\n'.join(rep) + '\n')
    print('\n'.join(rep))


if __name__ == '__main__':
    mp.freeze_support()
    main()
