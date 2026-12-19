import FoldPrefix

/-! Derive the interlevel messages from the same raw body used
for the path checks. The seven state digests are external here. -/
namespace FoldBody
open FieldStream (Block Tape)
open FoldStream (Step plan)
open DrawStream (Draws)
open QueryStream (Hash replay)
open CellStream (Shape)
open SuffixStream (folded)
section
set_option maxHeartbeats 1650000
set_option maxRecDepth 8192

structure Pins where
  barrier : Block
  symbols : Block

structure States where
  a : Pins
  b : Pins
  c : Pins
  terminal : Block

variable {hash : Hash} {m : Fin 3} {s : Shape} {p : Pins}
    {start mid last : Block} {n i k fuel r : Nat} {xs : List Nat}
    {a b c : Step} {ds : Draws} {l : Tape} {body remaining : ByteArray}

def values (v : ByteArray) :=
  (List.range 4).map fun j => v.extract (192*j) (192*(j+1))

def skip (s : Shape) (j : Fin 4) (xs : List Nat) (b : ByteArray) : Option ByteArray := do
  let size := ParcelStream.span s (IndexStream.width j) xs
  guard (size ≤ b.size)
  return b.extract size b.size

def locate (s : Shape) (m : Fin 3) (xs : List Nat) (b : ByteArray) := do
  let (_,u) ← SuffixStream.root b
  let v ← skip s m.castSucc xs u
  let rest ← SuffixStream.vector 12 v
  let words := values v
  guard (words.length = 4 ∧ words.all (fun w => w.size == 192))
  return (words,rest)

def finish (xs : List Nat) (b : ByteArray) : Option Unit := do
  let u ← SuffixStream.vector 64 b
  let v ← skip folded 3 xs u
  guard (v = ByteArray.empty)

def level (hash : Hash) (s : Shape) (m : Fin 3) (p : Pins)
    (fuel : Nat) (start : Block) (n : Nat) (b : ByteArray) := do
  let (ys,v,j,t) ← IndexHash.issue hash m.castSucc p.barrier fuel start n
  let (words,rest) ← locate s m ys b
  let ((ws,rs),w,k,u) ← FoldHash.stage hash p.symbols (plan ys).length words (fuel-t.length) v j
  return (Step.mk p.barrier p.symbols ws rs,ys,w,k,t++u,rest)

def pinned (p : Pins) (a : Step) : FoldPrefix.Inputs :=
  ⟨p.barrier,p.symbols,a.rows.map Prod.fst⟩

theorem linked (ok : level hash s m p fuel start n body = some (a,xs,last,k,l,remaining)) :
    locate s m xs body = some (a.rows.map Prod.fst,remaining) ∧
    FoldHash.issue hash m p.barrier p.symbols (a.rows.map Prod.fst) fuel start n =
      some ((a,xs),last,k,l) := by
  simp only [level,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨ys,v,j,t⟩,draw,⟨words,rest⟩,packet,⟨⟨ws,rs⟩,w,d,u⟩,run,eq⟩ := ok
  cases eq
  dsimp only at packet run ⊢
  obtain ⟨_,rows,_⟩ := FoldHash.staged run
  rw [rows]
  refine ⟨packet,?_⟩
  simp only [locate,bind,Option.bind_eq_some_iff] at packet
  obtain ⟨_,_,_,_,_,_,_,valid,eq⟩ := packet
  cases eq
  simp only [FoldHash.issue,bind,Option.bind_eq_some_iff]
  exact ⟨_,valid,_,draw,_,run,rfl⟩

def build (hash : Hash) (s : Shape) (p : States) (fuel : Nat)
    (start : Block) (n r : Nat) (body : ByteArray) := do
  let b₀ ← SuffixStream.front r body
  let (a,xs,v,i,t,b₁) ← level hash s 0 p.a fuel start n b₀
  let (b,ys,w,j,u,b₂) ← level hash folded 1 p.b (fuel-t.length) v i b₁
  let (c,zs,x,k,q,b₃) ← level hash folded 2 p.c (fuel-t.length-u.length) w j b₂
  let (ts,y,f,z) ← IndexHash.issue hash 3 p.terminal (fuel-t.length-u.length-q.length) x k
  let _ ← finish ts b₃
  return (a,b,c,Draws.mk xs ys zs ts,y,f,t++u++q++z)

variable {pins : States}

def routed (s : Shape) (r : Nat) (body : ByteArray) (ds : Draws) (a b c : Step) :=
  ∃ b₀ b₁ b₂ b₃,
    SuffixStream.front r body = some b₀ ∧
    locate s 0 ds.a b₀ = some (a.rows.map Prod.fst,b₁) ∧
    locate folded 1 ds.b b₁ = some (b.rows.map Prod.fst,b₂) ∧
    locate folded 2 ds.c b₂ = some (c.rows.map Prod.fst,b₃) ∧
    finish ds.d b₃ = some ()

theorem located (ok : build hash s pins fuel start n r body = some (a,b,c,ds,last,k,l)) :
    routed s r body ds a b c ∧
    FoldPrefix.build hash (pinned pins.a a) (pinned pins.b b) (pinned pins.c c)
      pins.terminal fuel start n = some (a,b,c,ds,last,k,l) := by
  simp only [build,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨b₀,front,⟨aa,xs,v,i,t,b₁⟩,one,⟨bb,ys,w,j,u,b₂⟩,two,⟨cc,zs,x,k,q,b₃⟩,three,
    ⟨ts,y,f,z⟩,four,⟨⟩,done,eq⟩ := ok
  cases eq
  dsimp only at two three four done ⊢
  obtain ⟨p,sa⟩ := linked one
  obtain ⟨h,sb⟩ := linked two
  obtain ⟨g,sc⟩ := linked three
  refine ⟨⟨_,_,_,_,front,p,h,g,done⟩,?_⟩
  simp only [FoldPrefix.build,pinned,bind,Option.bind_eq_some_iff]
  exact ⟨_,sa,_,sb,_,sc,_,four,rfl⟩

theorem consumed (ok : build hash s pins fuel start n r body = some (a,b,c,ds,last,k,l)) :
    routed s r body ds a b c ∧ l.length ≤ fuel ∧ n+l.length = k ∧ k < 2^64 ∧
    replay hash l = true ∧
    FoldInputs.scan start n l = some (a,b,c,pins.terminal,ds,last,k) := by
  obtain ⟨places,walk⟩ := located ok
  exact ⟨places,(FoldPrefix.consumed walk).2.2.2⟩

theorem exhausted (ok : finish xs body = some ()) :
    body.size = 64*64 + ParcelStream.span folded (IndexStream.width 3) xs := by
  simp only [finish,skip,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨b,coeff,v,⟨⟨⟩,room,eq⟩,done⟩ := ok
  cases eq
  simp [guard] at room done
  obtain ⟨len,eq,_⟩ := SuffixStream.fields coeff
  have size := congrArg ByteArray.size eq
  rw [ByteArray.size_append,ByteArray.size_extract] at size
  omega

end
end FoldBody
