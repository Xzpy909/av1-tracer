"""smt.py ROUNDS FILE,... NAME=PROGRAM[@KEY=VALUE,...]...: how long decoding on one thread takes alone, with the same work on another
core, and with the same work on the same core. Times in ms: the lowest and the median."""
import os, random, statistics, subprocess, sys, time

rounds, files = int(sys.argv[1]), sys.argv[2].split(',')
programs = []
for text in sys.argv[3:]:
    name, program = text.split('=', 1)
    program, _, settings = program.partition('@')
    programs.append((name, program, dict(s.split('=') for s in settings.split(',') if s)))
same = open('/sys/devices/system/cpu/cpu0/topology/thread_siblings_list').read().strip()
same = [int(x) for x in same.replace('-', ',').split(',')]
other = next(i for i in range(os.cpu_count()) if i not in same)
print('the same core:', same, 'another one:', other)
ways = {'alone': [0], 'two cores': [0, other], 'one core': same[:2]}

def run(program, settings, file, cpus):
    command = [program, '--threads', '1', file]
    if 'dav1d' in program:
        command = [program, '-q', '-i', file, '--threads', '1', '--muxer', 'null', '-o', '/dev/null']
        if 'MASK' in settings:
            command += ['--cpumask', settings['MASK']]
    running = {}
    for cpu in cpus:
        start = time.perf_counter()
        process = subprocess.Popen(['taskset', '-c', str(cpu)] + command, env={**os.environ, **settings},
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        running[process.pid] = start
    times = []
    while running:
        pid, status = os.wait()
        assert status == 0
        times.append(1000 * (time.perf_counter() - running.pop(pid)))
    return sum(times) / len(times)

times = {}
for _ in range(rounds):
    jobs = [(p, f, w) for p in programs for f in files for w in ways]
    random.shuffle(jobs)
    for (name, program, settings), file, way in jobs:
        times.setdefault((file, name, way), []).append(run(program, settings, file, ways[way]))
for file in files:
    print(file)
    for name, _, _ in programs:
        best = {w: min(times[file, name, w]) for w in ways}
        middle = {w: statistics.median(times[file, name, w]) for w in ways}
        print(f'  {name:16}' + ''.join(f'  {w} {best[w]:7.1f} {middle[w]:7.1f}' for w in ways)
              + f"  one core / alone {best['one core'] / best['alone']:5.3f} {middle['one core'] / middle['alone']:5.3f}")
