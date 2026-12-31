import re,sys
root=sys.argv[1]
def rd(f): return open(root+'/cpp/src/'+f).read()
def wr(f,s): open(root+'/cpp/src/'+f,'w').write(s)
open(root+'/cpp/src/prof.hpp','w').write('''#pragma once
#include <chrono>
#include <cstdio>
#include <map>
#include <string>
namespace prof {
struct E { double s = 0; long n = 0; long k = 0; };
struct All { std::map<std::string, E> m; ~All() { for (auto& [a, e] : m) std::fprintf(stderr, "PROF %-22s %9.3f s %9ld calls %9ld items\\n", a.c_str(), e.s, e.n, e.k); } };
inline All all;
struct T { E& e; std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
  explicit T(const char* a, long k = 0) : e(all.m[a]) { ++e.n; e.k += k; }
  ~T() { e.s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } };
}
''')
def ins(s,name):  # timer at the start of the body of function name
    n=0; out=s
    for m in list(re.finditer(r'\n(?:inline |static )?(?:[\w:<>, ]+) '+name+r'\((?:[^;{}()]|\([^()]*\)|\{\})*\) *(?:const *)?\{\n',s))[::-1]:
        k='long(w.cnt[K])' if name in('newton_direction','remove_rows','add_rows','correction','fix_var','free_var','reset') else '0'
        if name=='block_careful': k='b'
        lab=f'"{name}"' if name!='add_rows' else '(kind == Rows::fresh ? "add_rows fresh" : kind == Rows::kept ? "add_rows kept" : "add_rows dependent")'
        out=out[:m.end()]+f'  prof::T prof_({lab}, {k});\n'+out[m.end():]; n+=1
    print(name,n); return out
f=rd('face.hpp')
for nm in 'reset transition remove_rows fix_var free_var add_rows block_careful newton_direction correction still moves rows_alone block_schur block_ldl retest_dependent prove'.split(): f=ins(f,nm)
wr('face.hpp',f.replace('#pragma once\n','#pragma once\n#include "prof.hpp"\n',1))
for file,nms in (('predict.hpp',('working_set','minimize','factorize','update')),('path.hpp',('search',)),('engine.hpp',('iterate','restore')),('rules.hpp',('release_constraints','activate','multipliers','row_activity','ratio_test','directions'))):
    s=rd(file)
    for nm in nms: s=ins(s,nm)
    wr(file,s.replace('#pragma once\n','#pragma once\n#include "prof.hpp"\n',1))
