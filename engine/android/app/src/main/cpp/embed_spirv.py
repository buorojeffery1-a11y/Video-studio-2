#!/usr/bin/env python3
import pathlib, sys
src = pathlib.Path(sys.argv[1]).read_bytes()
out = pathlib.Path(sys.argv[2])
rows = []
for i in range(0, len(src), 12):
    rows.append('    ' + ', '.join(f'0x{b:02x}' for b in src[i:i+12]))
out.write_text('#pragma once\n#include <cstddef>\nstatic const unsigned char kVectorShaderSpv[] = {\n' + ',\n'.join(rows) + '\n};\nstatic const size_t kVectorShaderSpvSize = sizeof(kVectorShaderSpv);\n')
