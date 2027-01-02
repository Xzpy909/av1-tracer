"""repeat.py IN.ivf OUT.ivf COUNT: an IVF file with the first frame of another one several times"""
import sys
data = open(sys.argv[1], 'rb').read()
size = int.from_bytes(data[32:36], 'little')
frame = data[44:44 + size]
count = int(sys.argv[3])
with open(sys.argv[2], 'wb') as output:
    output.write(data[:24] + count.to_bytes(4, 'little') + data[28:32])
    for i in range(count):
        output.write(size.to_bytes(4, 'little') + i.to_bytes(8, 'little') + frame)
