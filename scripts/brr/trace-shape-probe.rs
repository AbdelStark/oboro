use oboro_core::sha512::{Sha512,sha512_four_with};
use oboro_sha512_simd::RuntimeSha512 as Cpu;
use std::{time::Instant,hint::black_box};

struct Fragments {prefix:Vec<u8>, kv:Vec<u8>, tail:Vec<u8>}
impl Fragments {
 fn new(lane:usize,pos:usize)->Self{
   let row=|role:&str,width:usize|16+role.len()+2*width;
   let d=b"OBORO-public-bf16-first-block-prefix-v1".len()+8+4*pos;
   let x=4096;let h=1024;let f=14336;let s=32*(pos+1);
   let a=d+72+row("residual-in",x)+row("input-norm-gamma",x)+row("input-norm",x)
     +row("query",x)+row("key",h)+row("value",h);
   let b=pos*(row("prior-key",h)+row("prior-value",h));
   let c=row("rotated-query",x)+row("rotated-key",h)+row("scaled-score",s)
     +row("attention-probability",s)+row("attention-context",x)
     +row("attention-output",x)+row("attention-residual",x)+row("post-norm-gamma",x)
     +row("post-norm",x)+row("gate",f)+row("up",f)+row("silu",f)+row("swiglu-product",f)
     +row("down",x)+row("residual-out",x);
   let mut z=0x5ca1ab1eu32^(503*lane as u32+509*pos as u32);
   let mut stream=|len:usize| (0..len).map(|_|{z ^=z<<13;z^=z>>17;z^=z<<5;z as u8}).collect();
   Self {prefix:stream(a),kv:stream(b),tail:stream(c)}
 }
 fn len(&self)->usize{self.prefix.len()+self.kv.len()+self.tail.len()}
 fn digest(&self)->[u8;64]{
   let mut s=Sha512::new();
   for x in [&self.prefix,&self.kv,&self.tail]{s.update_with::<Cpu>(x)}
   s.finalize()
 }
 fn copy(&self,dst:&mut Vec<u8>){
   dst.clear();dst.reserve(self.len());
   for x in [&self.prefix,&self.kv,&self.tail]{dst.extend_from_slice(x)}
 }
}
fn main(){
 let data:Vec<[Fragments;4]>=[32,128,256,384,512,640,768,896,1022].iter().map(|&p|std::array::from_fn(|i|Fragments::new(i,p))).collect();
 let refs:Vec<_>=data.iter().map(|t|t.each_ref().map(Fragments::digest)).collect();
 let bytes:usize=data.iter().flatten().map(Fragments::len).sum();
 let mut scratch:[Vec<u8>;4]=std::array::from_fn(|_|Vec::new());
 let n=4;
 eprintln!("{} {} bytes pass, {} passes/sample",Cpu::backend().as_str(),bytes,n);
 for test in "ABABBABAABBAABBAAB".chars(){
   let t=Instant::now();
   for _ in 0..n{
    for (block,expect) in data.iter().zip(&refs){
     let b=black_box(block);
     let got=if test=='A'{b.each_ref().map(Fragments::digest)}else{
      for (slot,f) in scratch.iter_mut().zip(b){f.copy(slot)}
      sha512_four_with::<Cpu>(scratch.each_ref().map(Vec::as_slice))
     };
     assert_eq!(got,*expect);
    }
   }
   eprintln!("{test} {} {}",bytes*n,t.elapsed().as_micros());
 }
}
