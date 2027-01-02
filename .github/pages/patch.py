"""patch.py [ONLY]: changes a copy of the source tree in the current directory for measuring, see mk2.sh"""
import re,sys,shutil,os
def change(p,*pairs):
    s=open(p).read()
    for a,b in pairs:
        assert a in s,(p,a); s=s.replace(a,b)
    open(p,'w').write(s)
s=open('src/simd/x86.rs').read()
# Both the old form, where each way returns its level, and the new one, which keeps a number.
for a,b in ((r'( +)((?:let level = )?if )!has!\("sse4\.1"\) \{',r'\1let limit = std::env::var("LEVEL").unwrap_or_default();\n\1\2!has!("sse4.1") || limit == "none" {'),
            (r'(\} else if !has!\("avx2" "bmi1" "bmi2" "fma" "lzcnt" "popcnt"\)) \{',r'\1 || limit == "sse4" {'),
            (r'(\} else if )(has!\("avx512f")',r'\1limit != "avx2" && \2')):
    s,n=re.subn(a,b,s,count=1); assert n==1,a
open('src/simd/x86.rs','w').write(s)
s=open('src/lib.rs').read()
s=re.sub(r'pub use encode::\{.*?\};\n','',s,flags=re.S).replace('pub mod avif;\n','').replace('mod encode;\n','')
open('src/lib.rs','w').write('#![allow(dead_code, unused)]\n'+s)
if os.path.exists('src/decoder.rs'):
    decoder='src/decoder.rs'
    change('src/decoder.rs',
 ('''        start(
            sequence,''','''        if no_draw() {
            let rows = decoded.plans.len();
            for plans in decoded.plans { self.pool.queue().keep_plans(plans, rows); }
            self.pool.queue().keep_block_grids((decoded.blocks, decoded.tx_sizes));
        } else { start(
            sequence,'''),
 ('''            picture.clone(),
            &self.pool,
        );
''','''            picture.clone(),
            &self.pool,
        );
        }
'''))
    change('src/decoder.rs',('let has_grain = self.film_grain && grain.apply;','let has_grain = self.film_grain && grain.apply && !no_draw();'))
else:
    decoder='src/decoder/mod.rs'
    if os.path.exists('src/decoder/rows.rs'):
        change('src/draw/mod.rs',("""        let queue = self.queue.clone();
""","""        if crate::decoder::no_draw() {
            self.queue.keep_plans(plans, self.handovers.len());
            return;
        }
        let queue = self.queue.clone();
"""))
    else:
        change('src/decoder/reading.rs',("""        let start = match self.sequence.info.bit_depth {
""","""        if crate::decoder::no_draw() {
            let rows = decoded.plans.len();
            for plans in decoded.plans { queue.keep_plans(plans, rows); }
            queue.keep_block_grids((decoded.blocks, decoded.tx_sizes));
            return;
        }
        let start = match self.sequence.info.bit_depth {
"""))
    change(decoder,('let has_grain = self.film_grain && grain.apply;','let has_grain = self.film_grain && grain.apply && !no_draw();'))
open(decoder,'a').write('''
pub(crate) fn no_draw() -> bool {
    static NO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NO.get_or_init(|| std::env::var_os("NODRAW").is_some())
}
''')
change('examples/av1dec.rs',('''        None => {
            for plane in frame.planes() {''','''        None => {
            if std::env::var_os("NODRAW").is_some() { return Ok(()); }
            for plane in frame.planes() {'''))
if 'ONLY2' in sys.argv:
    change('src/simd/mod.rs',
     ('                    Level::Avx512(simd) => return unsafe { with_avx512(simd, $($argument),*) },','                    Level::Avx512(_) => unreachable!(),'),
     ('                    Level::Sse4(simd) => return unsafe { with_sse4(simd, $($argument),*) },','                    Level::Sse4(_) => unreachable!(),'),
     ('''                    Level::Lower => {}
                }
            }
            #[inline(never)]''','''                    Level::Lower => {}
                }
                unreachable!()
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
            #[inline(never)]'''),
     ('''            with_others($($argument),*)
        }''','''            with_others($($argument),*)
            }
        }'''))
if 'ONLY' in sys.argv:
    change('src/simd/mod.rs',
     ('                    Level::Avx2(simd) => return unsafe { with_avx2(simd, $($argument),*) },','                    Level::Avx2(_) => unreachable!(),'),
     ('                    Level::Sse4(simd) => return unsafe { with_sse4(simd, $($argument),*) },','                    Level::Sse4(_) => unreachable!(),'),
     ('''                    Level::Lower => {}
                }
            }
            #[inline(never)]''','''                    Level::Lower => {}
                }
                unreachable!()
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
            #[inline(never)]'''),
     ('''            with_others($($argument),*)
        }''','''            with_others($($argument),*)
            }
        }'''))
for d in ('src/encode','src/avif'): shutil.rmtree(d,ignore_errors=True)
for f in ('av1enc','avif2ppm','ppm2avif'): os.remove(f'examples/{f}.rs')
change('Cargo.toml',('''[[example]]
name = "av1enc"
# It has tests for the options and the text that it shows.
test = true
''',''))
