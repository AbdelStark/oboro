import ProductPrefix
import FoldBody

/-! Rebuild every call after the last group from the original opening,
the registered dimensions and the seven separately checked digests. -/
namespace ReceiptHash
open FieldStream (Block Tape)
open QueryStream (Hash replay)
open CellStream (Shape)
open DecodedProjection (Tile)
open CausalEvaluation (Coordinates)
open FoldBody (States)
open M31Tower (E16)
open DrawStream (Draws)
open FoldStream (Step)
noncomputable section
set_option maxHeartbeats 1350000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {hash : Hash} {d : Tile} {s : Shape} {p : States}
    {start last : Block} {n fuel : ℕ} {l : Tape} {body : ByteArray}

def build (hash : Hash) (d : Tile) (s : Shape) (p : States)
    (fuel : ℕ) (start : Block) (body : ByteArray) := do
  let (_,_,_,a,b,_,h,m) ← ProductPrefix.build hash d body start fuel
  let (_,_,_,_,last,n,c) ← FoldBody.build hash s p (fuel-(a++b).length) h m
    (d.low+d.high+d.pos) body
  return (last,n,a++b++c)

structure Endpoints (d : Tile) where
  mix : List E16
  digest : Block
  counter : ℕ
  coordinates : Coordinates d
  handoff : Block
  atFold : ℕ
  a : Step
  b : Step
  c : Step
  draws : Draws

def Matches (d : Tile) (s : Shape) (p : States) (start : Block)
    (body : ByteArray) (last : Block) (n : ℕ) (l : Tape) :=
  ∃ (e : Endpoints d) (a b c : Tape),
    l = a++b++c ∧ 330+a.length = e.counter ∧ e.counter+b.length = e.atFold ∧
    e.atFold+c.length = n ∧
    ProductTable.load d body start l =
      some (e.mix,e.digest,e.counter,b++c,e.coordinates,e.handoff,e.atFold,c) ∧
    FoldInputs.scan e.handoff e.atFold c =
      some (e.a,e.b,e.c,p.terminal,e.draws,last,n) ∧
    FoldPrefix.data e.a = FoldBody.pinned p.a e.a ∧
    FoldPrefix.data e.b = FoldBody.pinned p.b e.b ∧
    FoldPrefix.data e.c = FoldBody.pinned p.c e.c ∧
    FoldBody.routed s (d.low+d.high+d.pos) body e.draws e.a e.b e.c

theorem consumed (ok : build hash d s p fuel start body = some (last,n,l)) :
    l.length ≤ fuel ∧ 330+l.length = n ∧ n < 2^64 ∧ replay hash l = true ∧
    Matches d s p start body last n l := by
  simp only [build,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨vs,u,i,a,b,z,v,j⟩,first,⟨sa,sb,sc,xs,w,k,c⟩,second,eq⟩ := ok
  cases eq
  dsimp only at second ⊢
  obtain ⟨cap,one,two,seen,read⟩ := ProductPrefix.loaded first
  obtain ⟨places,room,three,limit,played,scan⟩ := FoldBody.consumed second
  obtain ⟨pa,pb,pc,_⟩ := FoldPrefix.consumed (FoldBody.located second).2
  simp only [List.length_append] at cap room ⊢
  refine ⟨by omega,by omega,limit,?_,?_⟩
  · rw [QueryStream.appended,seen,played]; rfl
  · exact ⟨⟨vs,u,i,z,v,j,sa,sb,sc,xs⟩,a,b,c,rfl,one,two,three,read c,scan,pa,pb,pc,places⟩

open FoldBody (routed pinned)
open FoldPrefix (data)

private theorem level {m : Fin 3} {pin : FoldBody.Pins} {a : Step} {xs : List ℕ}
    {i : ℕ} {u : ByteArray}
    (ok : FoldHash.issue hash m pin.barrier pin.symbols (a.rows.map Prod.fst) fuel start i =
      some ((a,xs),last,n,l))
    (route : FoldBody.locate s m xs body = some (a.rows.map Prod.fst,u)) :
    FoldBody.level hash s m pin fuel start i body = some (a,xs,last,n,l,u) := by
  generalize vals : a.rows.map Prod.fst = vs at ok route
  simp only [FoldHash.issue,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨_,_,⟨ys,v,j,t⟩,draw,⟨⟨ws,rs⟩,w,d,r⟩,stage,eq⟩ := ok
  cases eq
  simp only [FoldBody.level,bind,Option.bind_eq_some_iff]
  exact ⟨_,draw,_,route,_,stage,rfl⟩

theorem suffix {m r : ℕ} {ds : Draws} {a b c : Step}
    (ok : FoldInputs.scan start m l = some (a,b,c,p.terminal,ds,last,n))
    (pa : data a = pinned p.a a) (pb : data b = pinned p.b b) (pc : data c = pinned p.c c)
    (route : routed s r body ds a b c) (seen : replay hash l = true)
    (room : n ≤ m+fuel) :
    FoldBody.build hash s p fuel start m r body = some (a,b,c,ds,last,n,l) := by
  have built := FoldPrefix.recovered ok seen room
  rw [pa,pb,pc] at built
  simp only [FoldPrefix.build,pinned,bind,Option.bind_eq_some_iff] at built
  obtain ⟨⟨⟨sa,xs⟩,v,i,t⟩,one,⟨⟨sb,ys⟩,w,j,u⟩,two,⟨⟨sc,zs⟩,x,k,q⟩,three,
    ⟨ts,y,f,z⟩,four,eq⟩ := built
  cases eq
  obtain ⟨b₀,b₁,b₂,b₃,front,a₁,b₁',c₁,done⟩ := route
  simp only [FoldBody.build,bind,Option.bind_eq_some_iff]
  exact ⟨_,front,_,level (pin := p.a) one a₁,_,level (pin := p.b) two b₁',
    _,level (pin := p.c) three c₁,_,four,(),done,rfl⟩

theorem recovered (ok : Matches d s p start body last n l)
    (seen : replay hash l = true) (room : n ≤ 330+fuel) :
    build hash d s p fuel start body = some (last,n,l) := by
  obtain ⟨e,a,b,c,rfl,_,_,endAt,read,scan,pa,pb,pc,route⟩ := ok
  obtain ⟨u,v,beg,mid,first⟩ := ProductPrefix.reconstructed read seen
    (fuel := fuel) (by omega)
  rw [beg,← List.append_assoc] at seen
  rw [QueryStream.appended,Bool.and_eq_true] at seen
  obtain ⟨cap,ha,hb,_⟩ := ProductPrefix.loaded first
  rw [List.length_append] at cap
  have second := suffix scan pa pb pc route seen.2 (fuel := fuel-(u++b).length)
    (by rw [List.length_append]; omega)
  have eq := List.append_cancel_right mid
  subst v
  simp only [build,bind,Option.bind_eq_some_iff]
  exact ⟨_,first,_,second,by rw [beg,List.append_assoc]; rfl⟩

theorem unique {ys : Tape} {k cost : ℕ} {other : Block}
    (a : Matches d s p start body last n l) (seen : replay hash l = true)
    (b : Matches d s p start body other k ys) (more : replay hash ys = true)
    (room : n ≤ 330+cost) (space : k ≤ 330+cost) :
    last = other ∧ n = k ∧ l = ys := by
  have eq := Option.some.inj ((recovered a seen room).symm.trans (recovered b more space))
  exact (Prod.mk.inj eq).imp_right Prod.mk.inj

end
end ReceiptHash
