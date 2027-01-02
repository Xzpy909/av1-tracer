#!/bin/bash
# Times av1dec from several commits and dav1d, and shows where the time goes.
set -e
# Names of programs, each with a commit
versions="before=ccd604b new=HEAD"
rounds=4
profiled="new dav1d"
mkdir -p work/clips work/bin
cd work

download() { # CLASS_RESOLUTION-ID BYTES
  local class=${1%%_*} size=${1#*_}
  [ -s "$1.mkv" ] || curl -sS --fail --max-time 300 -r "0-$2" -o "$1.mkv" \
    "https://storage.googleapis.com/ugc-dataset/original_videos/$class/${size%%-*}/$1.mkv"
}

encode() { # NAME SOURCE BYTES FRAMES PIXELS OPTIONS...
  local output=clips/$1.ivf source=$2 bytes=$3 frames=$4 pixels=$5
  shift 5
  if [ ! -s "$output" ]; then
    download "$source" "$bytes"
    ffmpeg -nostdin -v error -y -i "$source.mkv" -frames:v "$frames" -pix_fmt "$pixels" "$@" -an \
      -f ivf "$output" 2> /dev/null || rm -f "$output"
  fi
  ls -l "$output" | awk '{ print $5, $9 }'
}

case $1 in
prepare)
  sudo apt-get update -qq
  sudo apt-get install -y -qq ffmpeg meson ninja-build > /dev/null
  sudo apt-get install -y -qq linux-tools-common "linux-tools-$(uname -r)" > /dev/null || true
  lscpu
  aom="-c:v libaom-av1 -cpu-used 6 -b:v 0 -row-mt 1 -threads 4"
  svt="-c:v libsvtav1 -preset 6"
  encode sport8 Sports_1080P-19d8 390000000 120 yuv420p $svt -crf 35
  encode ball8 Sports_1080P-6571 390000000 120 yuv420p $svt -crf 32
  encode anim8 Animation_1080P-05f8 390000000 120 yuv420p $aom -crf 30
  encode game8 Gaming_1080P-12d4 390000000 120 yuv420p $aom -crf 32
  encode hdr10 HDR_1080P-206d 760000000 120 yuv420p10le $svt -crf 35
  encode talk10g Vlog_1080P-6686 390000000 120 yuv420p10le $svt -crf 32 -svtav1-params film-grain=10
  encode detail10 Vlog_1080P-010b 390000000 60 yuv420p10le $svt -crf 30
  rm -f ./*.mkv
  ;;
build)
  git clone -q --depth 1 --branch 1.6.0 https://code.videolan.org/videolan/dav1d.git dav1d
  meson setup dav1d/build dav1d --buildtype release -Ddefault_library=static -Denable_tests=false \
    > /dev/null
  ninja -C dav1d/build > /dev/null
  cp dav1d/build/tools/dav1d bin/dav1d
  for version in $versions; do
    name=${version%%=*}
    git worktree add -f "tree-$name" "${version#*=}" > /dev/null
    (
      cd "tree-$name"
      cp ../../.github/pages/pages.rs examples/
      CARGO_TARGET_DIR=$PWD/target cargo build --release --example av1dec --example pages \
        2>&1 | tail -1
      cp target/release/examples/av1dec "../bin/$name"
      cp target/release/examples/pages "../bin/$name-pages"
    ) &
  done
  wait
  ls -l bin
  ;;
time)
  names="dav1d"
  for version in $versions; do names="$names ${version%%=*}"; done
  # The samples have to be right.
  for clip in clips/*.ivf; do
    expected=$(bin/dav1d -q -i "$clip" --muxer yuv -o - | md5sum)
    for version in $versions; do
      name=${version%%=*}
      [ "$(bin/"$name" --threads 4 "$clip" - | md5sum)" = "$expected" ] || echo "$name: $clip is wrong"
    done
  done
  python3 - "$rounds" $names <<'P'
import glob, math, os, random, statistics, subprocess, sys, time
rounds, names = int(sys.argv[1]), sys.argv[2:]
clips = sorted(glob.glob('clips/*.ivf'))
def run(name, clip, threads):
    command = [f'bin/{name.split("@")[0]}', '--threads', threads]
    if name.startswith('dav1d'):
        command += ['-q', '-i', clip, '--muxer', 'null', '-o', '/dev/null']
        if '@' in name: command += ['--cpumask', name.split('@')[1]]
    else:
        command += [clip]
    start = time.perf_counter()
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return (time.perf_counter() - start) * 1000
names = [names[0], 'dav1d@neon'] + names[1:]
for threads in ['1', '4']:
    times = {}
    for _ in range(rounds):
        jobs = [(name, clip) for name in names for clip in clips]
        random.shuffle(jobs)
        for name, clip in jobs:
            times.setdefault((name, clip), []).append(run(name, clip, threads))
    print(f'== {threads} threads, ms: median, lowest')
    print('clip'.ljust(10), *[name.rjust(16) for name in names])
    for clip in clips:
        row = [times[name, clip] for name in names]
        print(os.path.basename(clip)[:-4].ljust(10),
              *[f'{statistics.median(t):8.0f}{min(t):8.0f}' for t in row])
    for what in [statistics.median, min]:
        means = [math.exp(statistics.mean(math.log(what(times[n, c])) for c in clips)) for n in names]
        print('mean'.ljust(10), *[f'{mean:8.0f} x{means[0] / mean:6.3f}' for mean in means])
P
  ;;
pages)
  for threads in 1 4; do
    for round in 1 2; do
      for version in $versions; do
        echo "${version%%=*}"
        "bin/${version%%=*}-pages" 15 $threads ../.github/pages/light-*.avif
      done
    done
  done
  ;;
encode)
  bin/dav1d -q -i clips/sport8.ivf --muxer yuv4mpeg2 -o in.y4m -l 12
  python3 - <<'P'
import hashlib, statistics, subprocess, time
for speed in ['2', '8']:
    for cores in ['0', '0-3']:
        times, sums = {}, {}
        for _ in range(3):
            for name in ['main', 'new']:
                start = time.perf_counter()
                subprocess.run(['taskset', '-c', cores, f'bin/{name}-enc', '--quiet', '--speed', speed,
                                'in.y4m', f'{name}.ivf'], check=True, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
                times.setdefault(name, []).append(time.perf_counter() - start)
                sums[name] = hashlib.md5(open(f'{name}.ivf', 'rb').read()).hexdigest()
        row = {name: f'{statistics.median(t):.2f} {min(t):.2f}' for name, t in times.items()}
        same = 'same files' if len(set(sums.values())) == 1 else 'DIFFERENT files'
        print(f'encoding at speed {speed}, cores {cores}, seconds (median, lowest):', row, same)
P
  ;;
profile)
  sudo sysctl -q kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0 || true
  for clip in ball8 anim8 hdr10; do
    for name in $profiled; do
      options="--threads 1 clips/$clip.ivf"
      [ "$name" = dav1d ] && options="--threads 1 -q -i clips/$clip.ivf --muxer null -o /dev/null"
      echo "== $clip $name"
      perf record -q -F 8000 -o perf.data bin/$name $options > /dev/null 2>&1 || true
      perf report -i perf.data --stdio --sort symbol --percent-limit 0.3 2> /dev/null |
        grep -v '^$' | cut -c1-150 || true
      [ "$name" = dav1d ] || python3 - bin/$name "$clip" <<'P'
# The instructions of our functions that take most of the time, with the number of samples
import collections, re, subprocess, sys
program, clip = sys.argv[1:]
def lines(*command):
    return subprocess.run(command, capture_output=True, text=True).stdout.splitlines()
counts = collections.defaultdict(collections.Counter)
for line in lines('perf', 'script', '-i', 'perf.data', '--no-demangle', '-F', 'ip,sym,symoff'):
    found = re.match(r'\s*[0-9a-f]+\s+(\S+)\+0x([0-9a-f]+)', line)
    if found: counts[found[1]][int(found[2], 16)] += 1
total = sum(sum(c.values()) for c in counts.values())
for symbol, places in sorted(counts.items(), key=lambda item: -sum(item[1].values()))[:16]:
    samples = sum(places.values())
    code = []
    for line in lines('objdump', '-d', '--no-show-raw-insn', f'--disassemble={symbol}', program):
        found = re.match(r'\s*([0-9a-f]+):\s+(.*)', line)
        if found: code.append((int(found[1], 16), found[2].split('//')[0].split('<')[0].strip()))
    if not code: continue
    print(f'## {clip} {100 * samples / total:.2f} % {samples} samples {symbol}')
    start, block = code[0][0], []
    for place, text in code + [(None, 'b')]:
        if place is not None: block.append((places[place - start], place, text))
        if re.match(r'(b|bl|cbn?z|tbn?z|ret)\b', text):
            if sum(c for c, _, _ in block) >= 0.012 * samples:
                print(f'-- {100 * sum(c for c, _, _ in block) / samples:.1f} %, {len(block)} instructions')
                for c, place, text in block: print(f'{c:5d} {place:x} {text}')
            block = []
P
    done
  done
  ;;
esac
