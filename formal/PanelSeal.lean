import PanelInputs

/-! A successful panel reader on the generated header has the same
state on any continuation. No later transcript record can supply a
missing panel. -/
namespace PanelSeal
open FieldStream (Block Tape)
open PrefixStream (Item Request parse)
open PanelStream (Tile Panel)
open QueryStream (Hash replay)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192

variable {xs : List Item} {d : Tile} {ps : List Panel} {h last : Block}
    {n : Nat} {l t : Tape} {rs : List Request}

theorem parsed (ok : parse xs h n l = some (rs,last,t)) (suffix : Tape) :
    parse xs h n (l++suffix) = some (rs,last,t++suffix) := by
  induction xs generalizing h n l rs with
  | nil => cases ok; rfl
  | cons step xs ih =>
    cases l with
    | nil => cases step <;> contradiction
    | cons a l =>
      obtain ⟨x,v⟩ := a
      cases step with
      | single op =>
        rw [parse] at ok
        rw [List.cons_append,parse]
        split at ok
        · rename_i valid
          rw [ite_eq_left valid]
          exact ih ok
        · contradiction
      | pair count =>
        cases l with
        | nil => contradiction
        | cons b l =>
          obtain ⟨y,w⟩ := b
          rw [parse] at ok
          rw [List.cons_append,List.cons_append,parse]
          split at ok
          · rename_i valid
            rw [ite_eq_left valid]
            simp only [bind,Option.bind_eq_some_iff] at ok ⊢
            obtain ⟨⟨ys,z,r⟩,next,eq⟩ := ok
            cases eq
            exact ⟨_,ih next,rfl⟩
          · contradiction

theorem extended (ok : PanelStream.check d ps l = some (rs,last,[])) (suffix : Tape) :
    PanelStream.check d ps (l++suffix) = some (rs,last,suffix) := by
  obtain ⟨read,replies,enroll,links⟩ := PanelStream.checked ok
  have rest : PrefixStream.read (l++suffix) = some (rs,last,suffix) := by
    obtain ⟨v,u,rfl,next⟩ := PrefixStream.start read
    simp [PrefixStream.read,parsed next suffix]
  have same : PanelStream.enrollment d (l++suffix) = true := by
    match l with
    | _::_::(_,w)::(x,v)::(y,b)::xs => exact enroll
    | [] | [_] | [_,_] | [_,_,_] | [_,_,_,_] => simp [PanelStream.enrollment] at enroll
  simp [PanelStream.check,rest,replies,same,links,guard]

def endState (hash : Hash) (d : Tile) (ps : List Panel) := do
  let l := PanelInputs.header hash d ps
  guard (l.length = 331)
  let (rs,last,t) ← PanelStream.check d ps l
  guard t.isEmpty
  return (rs,last)

theorem started {hash : Hash} (ok : endState hash d ps = some (rs,last)) (suffix : Tape) :
    (PanelInputs.header hash d ps).length = 331 ∧
    PanelStream.check d ps (PanelInputs.header hash d ps ++ suffix) =
      some (rs,last,suffix) := by
  simp only [endState,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨⟩,len,⟨xs,h,t⟩,checked,⟨⟩,done,eq⟩ := ok
  cases eq
  cases t with
  | cons => simp [guard] at done
  | nil => exact ⟨by simpa [guard] using len,extended checked suffix⟩

end
end PanelSeal
