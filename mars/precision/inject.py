from pathlib import Path
import sys
s=Path('src/marsv4_cpu_ref.h').read_text()
i=s.index('const float* ef_h = E_st + h * 4096;')
j=s.index('// Vectorized 8-wide factored Vmat',i)
part=s[i:j]
# Each AVX query pair is within one quadrant. Patch K and V reads only.
assert part.count('for (int i = 0; i < 64; i += 2) {')==1
part='wire::Messages msg(sx,sy,sz,st_idx);\n                '+part.replace('i += 2) {','i += 2) {\n                    const auto& transmitted=msg.a[wire::region(i)];')
for k,axis in enumerate('xyz'):
    token='_mm256_load_ps(s'+axis+' + j)'
    assert part.count(token)==2
    part=part.replace(token,'_mm256_load_ps(transmitted['+str(k)+'] + j)')
Path(sys.argv[1],'wire_ref.h').write_text(s[:i]+part+s[j:])
