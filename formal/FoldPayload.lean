import FoldHash

/-! Recover the fixed-width byte payloads from the actual framed
records. Their lengths are checked independently by the reader. -/
namespace FoldPayload
open FieldStream (put Block Tape)
open ProductStream (Result)
open FoldInputs (payload block Rows)
open FoldStream (Step)
section
set_option maxHeartbeats 950000
set_option maxRecDepth 8192

variable {m : Fin 4} {h root last : Block} {n i k : Nat} {l t : Tape} {out : Result}
    {xs : List Nat} {bs : List ByteArray} {rs : Rows} {val label tag : ByteArray}

theorem width (ok : payload n l = some val) : val.size = n := by
  match l with
  | [] => contradiction
  | (x,z)::s =>
    rw [payload] at ok
    split at ok
    · cases ok
      rw [ByteArray.size_extract]
      omega
    · contradiction

private theorem ending (a b : ByteArray) (z : Block) (r : Tape) :
    payload b.size ((a++b,z)::r) = some b := by
  rw [payload,ite_eq_left (by rw [ByteArray.size_append]; omega)]
  exact congrArg some (ByteArray.extract_append_eq_right
    (by rw [ByteArray.size_append]; omega) ByteArray.size_append)

private theorem full (ok : payload 64 l = some root.val) : block l = some root := by
  simp [block,ok,root.property]

theorem absorbed (ok : ProductStream.absorb tag label val h n l = some out) :
    payload val.size l = some val := by
  obtain ⟨z,j,r⟩ := out
  obtain ⟨_,_,rfl⟩ := ProductStream.absorbed.mp ok
  simp only [ProductStream.data,IndexStream.event,FieldStream.part,← ByteArray.append_assoc]
  exact ending ..

theorem started (ok : DrawStream.read m root h n l = some (xs,last,k,t)) :
    block l = some root := by
  simp only [DrawStream.read,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨_,seen,_⟩ := ok
  obtain ⟨_,v,w,r,rfl,_⟩ := IndexStream.first seen
  apply full
  suffices payload root.val.size ((IndexStream.barrier m h n root,v)::(IndexStream.seed m v (n+2),w)::r) = some root.val by
    simpa only [root.property] using this
  simp only [IndexStream.barrier,IndexStream.event,FieldStream.part,← ByteArray.append_assoc]
  exact ending ..

theorem weighted (ok : FoldStream.batch bs i h n l = some out) :
    FoldInputs.weights bs.length i h n l = some (bs,out) := by
  induction bs generalizing i h n l with
  | nil => cases ok; rfl
  | cons x xs ih =>
    rw [FoldStream.batch] at ok
    simp only [bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨b,j,r⟩,draw,step⟩ := ok
    rw [List.length_cons,FoldInputs.weights]
    simp only [bind,Option.bind_eq_some_iff]
    exact ⟨(x,b,j,r),ProductStream.drawn.mp draw,_,ih step,rfl⟩

def Valid (rs : Rows) := ∀ v ∈ rs.map Prod.fst, v.size = 192

theorem proper {count : Nat} (ok : FoldInputs.rounds count i h n l = some (rs,out)) :
    Valid rs := by
  induction count generalizing i n h l rs with
  | zero => cases ok; simp [Valid]
  | succ count ih =>
    rw [FoldInputs.rounds] at ok
    simp only [bind,Option.bind_eq_some_iff] at ok
    obtain ⟨a,p,_,_,_,_,⟨ys,r⟩,more,eq⟩ := ok
    cases eq
    intro v hv
    rcases List.mem_cons.mp hv with e | e
    · exact e.symm ▸ width p
    · exact ih more v e

theorem rounded (ok : FoldStream.rounds rs i h n l = some out)
    (valid : Valid rs) : FoldInputs.rounds rs.length i h n l = some (rs,out) := by
  induction rs generalizing i h n l with
  | nil => cases ok; rfl
  | cons ab rs ih =>
    obtain ⟨a,x⟩ := ab
    rw [FoldStream.rounds] at ok
    simp only [bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨u,j,r⟩,first,⟨w,m,s⟩,draw,step⟩ := ok
    have msg := absorbed first
    rw [valid a List.mem_cons_self] at msg
    have next : Valid rs := fun v hv => valid v (List.mem_cons_of_mem _ hv)
    rw [List.length_cons,FoldInputs.rounds]
    simp only [bind,Option.bind_eq_some_iff]
    exact ⟨a,msg,_,first,(x,w,m,s),ProductStream.drawn.mp draw,_,ih step next,rfl⟩

theorem level {j : Fin 3} {s : Step} :
    FoldInputs.level j h n l = some (s,xs,last,k,t) ↔
      DrawStream.level j s h n l = some (xs,last,k,t) ∧ Valid s.rows := by
  constructor
  · intro ok
    refine ⟨FoldInputs.linked ok,?_⟩
    simp only [FoldInputs.level,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨_,_,_,_,_,_,_,_,_,_,⟨rs,r⟩,read,eq⟩ := ok
    cases eq
    exact proper read
  · rintro ⟨ok,valid⟩
    simp only [DrawStream.level,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨ys,b,i,r⟩,draw,⟨⟩,shape,⟨v,j,u⟩,symbol,⟨w,p,a⟩,weights_,_,rounds_,eq⟩ := ok
    cases eq
    simp [guard] at shape
    have sym := absorbed symbol
    rw [s.symbols.property] at sym
    have weight := weighted weights_
    have rows := rounded rounds_ valid
    rw [shape.1] at weight
    rw [shape.2] at rows
    simp only [FoldInputs.level,bind,Option.bind_eq_some_iff]
    exact ⟨_,started draw,_,draw,_,full sym,_,symbol,_,weight,_,rows,rfl⟩

end
end FoldPayload
