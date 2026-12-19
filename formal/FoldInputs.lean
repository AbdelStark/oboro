import QueryStream

/-! Recover the four barrier values and all three fold records from the raw tape. -/
namespace FoldInputs
open FieldStream (Block Tape sample put)
open FoldStream (Step plan)
open DrawStream (Draws)
open ProductStream (Result absorb draw)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192

def payload (size : Nat) : Tape → Option ByteArray
  | [] => none
  | (x,_)::_ =>
    if size ≤ x.size then some (x.extract (x.size-size) x.size) else none

def block (l : Tape) : Option Block := do
  let b ← payload 64 l
  if h : b.size = 64 then some ⟨b,h⟩ else none

def weights : Nat → Nat → Block → Nat → Tape → Option (List ByteArray × Result)
  | 0,_,h,n,l => some ([],h,n,l)
  | m+1,i,h,n,l => do
    let (a,b,j,t) ← sample "pcs-interlevel-rlc".toUTF8 (put 8 i) h n ByteArray.empty l
    let (xs,res) ← weights m (i+1) b j t
    return (a::xs,res)

theorem weighted {m i n : Nat} {h : Block} {l : Tape} {xs : List ByteArray} {res : Result}
    (ok : weights m i h n l = some (xs,res)) :
    xs.length = m ∧ FoldStream.batch xs i h n l = some res := by
  induction m generalizing i n h l xs with
  | zero =>
    rw [weights] at ok
    cases ok
    exact ⟨rfl,rfl⟩
  | succ m ih =>
    rw [weights] at ok
    simp only [bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨a,b,j,t⟩,taken,⟨vs,r⟩,rest,eq⟩ := ok
    cases eq
    obtain ⟨len,seen⟩ := ih rest
    refine ⟨by rw [List.length_cons,len],?_⟩
    rw [FoldStream.batch]
    simp only [bind,Option.bind_eq_some_iff]
    exact ⟨(b,j,t),ProductStream.drawn.mpr taken,seen⟩

abbrev Rows := List (ByteArray × ByteArray)

def rounds : Nat → Nat → Block → Nat → Tape → Option (Rows × Result)
  | 0,_,h,n,l => some ([],h,n,l)
  | m+1,i,h,n,l => do
    let vals ← payload 192 l
    let (a,j,r) ← absorb "pcs-interlevel-round".toUTF8 (put 4 i) vals h n l
    let (z,b,k,t) ← sample "pcs-interlevel-sumcheck".toUTF8 (put 4 i) a j ByteArray.empty r
    let (xs,res) ← rounds m (i+1) b k t
    return ((vals,z)::xs,res)

theorem rounded {m i n : Nat} {h : Block} {l : Tape} {xs : Rows} {res : Result}
    (ok : rounds m i h n l = some (xs,res)) :
    xs.length = m ∧ FoldStream.rounds xs i h n l = some res := by
  induction m generalizing i n h l xs with
  | zero =>
    rw [rounds] at ok
    cases ok
    exact ⟨rfl,rfl⟩
  | succ m ih =>
    rw [rounds] at ok
    simp only [bind,Option.bind_eq_some_iff] at ok
    obtain ⟨vals,_,⟨a,j,u⟩,seen,⟨z,b,k,t⟩,taken,⟨vs,r⟩,rest,eq⟩ := ok
    cases eq
    obtain ⟨len,read⟩ := ih rest
    refine ⟨by rw [List.length_cons,len],?_⟩
    rw [FoldStream.rounds]
    simp only [bind,Option.bind_eq_some_iff]
    exact ⟨(a,j,u),seen,(b,k,t),ProductStream.drawn.mpr taken,read⟩

def level (m : Fin 3) (h : Block) (n : Nat) (l : Tape) :
    Option (Step × List Nat × Result) := do
  let root ← block l
  let (raw,b,j,s) ← DrawStream.read m.castSucc root h n l
  let sym ← block s
  let (q,k,t) ← absorb "pcs-interlevel-symbols".toUTF8 ByteArray.empty sym.val b j s
  let (ws,d,v,u) ← weights (plan raw).length 0 q k t
  let (rs,res) ← rounds 4 0 d v u
  return (⟨root,sym,ws,rs⟩,raw,res)

theorem linked {m : Fin 3} {n : Nat} {h : Block} {l : Tape} {a : Step}
    {xs : List Nat} {res : Result} (ok : level m h n l = some (a,xs,res)) :
    DrawStream.level m a h n l = some (xs,res) := by
  simp only [level,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨root,_,⟨raw,b,j,s⟩,read,sym,_,⟨q,k,t⟩,logged,
    ⟨ws,d,v,u⟩,rlc,⟨rs,r⟩,check,eq⟩ := ok
  cases eq
  obtain ⟨lw,rw⟩ := weighted rlc
  obtain ⟨lr,rr⟩ := rounded check
  simp only [DrawStream.level,bind,Option.bind_eq_some_iff]
  exact ⟨(raw,b,j,s),read,(),by simp [guard,lw,lr],(q,k,t),logged,(d,v,u),rw,r,rr,rfl⟩

def scan (h : Block) (n : Nat) (l : Tape) :
    Option (Step × Step × Step × Block × Draws × Block × Nat) := do
  let (a,xs,v,i,s) ← level 0 h n l
  let (b,ys,w,j,t) ← level 1 v i s
  let (c,zs,x,k,u) ← level 2 w j t
  let root ← block u
  let (ts,y,f,r) ← DrawStream.read 3 root x k u
  guard r.isEmpty
  return (a,b,c,root,⟨xs,ys,zs,ts⟩,y,f)

variable {a b c : Step} {root h y : Block} {n f : Nat} {l : Tape} {ds : Draws}

theorem scanned (ok : scan h n l = some (a,b,c,root,ds,y,f)) :
    DrawStream.scan a b c root h n l = some (ds,y,f) := by
  simp only [scan,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨sa,xs,v,i,s⟩,la,⟨sb,ys,w,j,t⟩,lb,⟨sc,zs,x,k,u⟩,lc,z,_,
    ⟨ts,o,q,r⟩,read,⟨⟩,done,eq⟩ := ok
  cases eq
  simp only [DrawStream.scan,bind,Option.bind_eq_some_iff]
  exact ⟨(xs,v,i,s),linked la,(ys,w,j,t),linked lb,(zs,x,k,u),linked lc,
    (ts,o,q,r),read,(),done,rfl⟩

open QueryStream (Hash Paths paths)
open DrawStream (trace)

def check (hash : Hash) (h : Block) (n : Nat) (l : Tape)
    (r : Nat) (shape : CellStream.Shape) (src : Nat) (base : Block) (body : ByteArray) :
    Option (Step × Step × Step × Block × Draws × Block × Nat × Paths hash) := do
  let (a,b,c,root,x,v,k) ← scan h n l
  let p ← paths hash r shape src x body
  let _ ← SuffixStream.check r shape src base
    (trace x.a p.a.path) (trace x.b p.b.path) (trace x.c p.c.path) (trace x.d p.d.path) body
  return (a,b,c,root,x,v,k,p)

theorem checked {hash : Hash} {r src : Nat} {shape : CellStream.Shape}
    {base : Block} {body : ByteArray} {p : Paths hash}
    (ok : check hash h n l r shape src base body = some (a,b,c,root,ds,y,f,p)) :
    QueryStream.check hash a b c root h n l r shape src base body = some (ds,y,f,p) := by
  simp only [check,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨sa,sb,sc,z,x,v,k⟩,seen,ps,read,⟨⟩,done,eq⟩ := ok
  cases eq
  simp only [QueryStream.check,bind,Option.bind_eq_some_iff]
  exact ⟨(x,v,k),scanned seen,p,read,(),done,rfl⟩

end
end FoldInputs
