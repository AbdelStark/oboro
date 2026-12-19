import DrawStream

/-! Rebuild every salted leaf and ordered parent call from the opening,
the actual draws and a hash callback. No precomputed path logs. -/
namespace QueryStream
open FieldStream (Block Tape)
open PathStream (Nodes Siblings children parent)
open CellStream (Shape)
open DrawStream (Draws Path trace)
open SuffixStream (vector root folded)
section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192

abbrev Hash := ByteArray → Block

structure Call (hash : Hash) where
  input : ByteArray
  room : input.size < 2^64
  answer : Block
  computed : answer = hash input

variable {hash : Hash}

def ask (hash : Hash) (b : ByteArray) : Option (Call hash) :=
  if h : b.size < 2^64 then some ⟨b,h,hash b,rfl⟩ else none

def records (xs : List (Call hash)) : Tape := xs.map fun x => (x.input,x.answer)

structure Level (hash : Hash) where
  leaves : List (Call hash)
  parents : List (Call hash)

def Level.path (a : Level hash) : Path := (records a.leaves,records a.parents)

structure Paths (hash : Hash) where
  a : Level hash
  b : Level hash
  c : Level hash
  d : Level hash

def layer (hash : Hash) : Nat → Nodes → Siblings → Option (Nodes × Siblings × List (Call hash))
  | _, [], todo => some ([],todo,[])
  | 0, _::_, _ => none
  | fuel+1, (i,a)::xs, todo => do
    let c ← children i a xs todo
    let e ← ask hash (parent c.left c.right)
    let (ys,more,u) ← layer hash fuel c.rest c.more
    return ((i/2,e.answer)::ys,more,e::u)

def walk (hash : Hash) : Nat → Nodes → Siblings → Option (List (Call hash))
  | 0, [(0,_)], [] => some []
  | 0, _, _ => none
  | n+1, xs, todo => do
    let (ys,more,u) ← layer hash xs.length xs todo
    return u ++ (← walk hash n ys more)

def parcel (hash : Hash) (s : Shape) (src n : Nat) (js : List Nat)
    (b : ByteArray) : Option (Level hash) := do
  let k := PathCount.siblings n js
  if valid : (k + js.length)*64 ≤ b.size then
    let salts := ParcelStream.blocks b (k*64) js.length (by omega)
    let todo := List.ofFn (ParcelStream.blocks b 0 k (by omega))
    let body := b.extract ((k+js.length)*64) b.size
    let xs ← CellStream.unpack (js.length*s.sent) body
    let keys := js.toArray
    let es ← (List.finRange js.length).mapM fun i =>
      ask hash (CellStream.leaf src s.rows (keys[i.val]'(by simp [keys]))
        (salts i) (CellStream.body s xs i.val))
    let ps ← walk hash n (js.zip (es.map Call.answer)) todo
    return ⟨es,ps⟩
  else none

def part (hash : Hash) (s : Shape) (src : Nat) (k : Fin 4) (xs : List Nat)
    (b : ByteArray) : Option (Level hash × ByteArray) := do
  guard (xs.length = 8*IndexStream.whole k + IndexStream.tail k)
  let n := IndexStream.width k
  let m := ParcelStream.span s n xs
  guard (m ≤ b.size)
  let p ← parcel hash s (src+k.val) n (FoldStream.plan xs) (b.extract 0 m)
  return (p,b.extract m b.size)

def paths (hash : Hash) (r : Nat) (s : Shape) (src : Nat) (ds : Draws)
    (b : ByteArray) : Option (Paths hash) := do
  guard (src+3 < 2^32 ∧ s.high ≤ 18 ∧ 0 < s.digits ∧ s.digits ≤ s.height ∧ s.height ≤ 8 ∧
    0 < s.occupied ∧ s.occupied ≤ 2^s.high)
  let start ← SuffixStream.front r b
  let (_,u) ← root start
  let (p,v) ← part hash s src 0 ds.a u
  let (_,w) ← root (← vector 12 v)
  let (q,x) ← part hash folded src 1 ds.b w
  let (_,y) ← root (← vector 12 x)
  let (a,z) ← part hash folded src 2 ds.c y
  let (c,last) ← part hash folded src 3 ds.d (← vector 64 (← vector 12 z))
  guard (last = ByteArray.empty)
  return ⟨p,q,a,c⟩

def check (hash : Hash) (a b c : FoldStream.Step) (f h : Block) (n : Nat) (l : Tape)
    (rounds : Nat) (shape : Shape) (src : Nat) (base : Block) (body : ByteArray) :
    Option (Draws × Block × Nat × Paths hash) := do
  let (x,v,k) ← DrawStream.scan a b c f h n l
  let p ← paths hash rounds shape src x body
  let _ ← SuffixStream.check rounds shape src base
    (trace x.a p.a.path) (trace x.b p.b.path) (trace x.c p.c.path) (trace x.d p.d.path) body
  return (x,v,k,p)

theorem joined {a b c : FoldStream.Step} {f h base v : Block} {n rounds src k : Nat}
    {l : Tape} {shape : Shape} {body : ByteArray} {ds : Draws} {p : Paths hash}
    (ok : check hash a b c f h n l rounds shape src base body = some (ds,v,k,p)) :
    paths hash rounds shape src ds body = some p ∧
    DrawStream.check a b c f h n l rounds shape src base p.a.path p.b.path p.c.path p.d.path body =
      some (ds,v,k) := by
  simp only [check,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨x,y,z⟩,draw,r,read,⟨⟩,endp,done⟩ := ok
  simp only [pure,Option.some.injEq,Prod.mk.injEq] at done
  obtain ⟨rfl,rfl,rfl,rfl⟩ := done
  exact ⟨read,by simp [DrawStream.check,draw,endp]⟩

def replay (hash : Hash) (l : Tape) :=
  l.all fun e => if e.1.size < 2^64 then decide (e.2 = hash e.1) else false

def Level.calls (u : Level hash) := u.path.1 ++ u.path.2

def Paths.calls (p : Paths hash) :=
  (p.a.calls ++ p.b.calls) ++ (p.c.calls ++ p.d.calls)

def history (rows events : Tape) (p : Paths hash) := (rows ++ events) ++ p.calls

theorem played {l : Tape} : replay hash l = true ↔
    ∀ e ∈ l, e.1.size < 2^64 ∧ e.2 = hash e.1 := by
  simp [replay,List.all_eq_true]

theorem responses (xs : List (Call hash)) : replay hash (records xs) = true := by
  rw [played]
  intro e mem
  obtain ⟨x,_,rfl⟩ := List.mem_map.mp mem
  exact ⟨x.room,x.computed⟩

theorem appended (xs ys : Tape) :
    replay hash (xs ++ ys) = (replay hash xs && replay hash ys) := by
  simp [replay]

theorem generated (p : Paths hash) {rows events : Tape}
    (seen : replay hash (rows ++ events) = true) :
    replay hash (history rows events p) = true := by
  rw [history,appended,seen]
  simp only [Paths.calls,Level.calls,Level.path,appended,responses,Bool.and_true]

end
end QueryStream
