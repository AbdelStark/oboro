import FieldStream

/-! Ordered Ext16 assignments on a byte tape. Rejections advance only
the sampler, never the outer list of scheduled coordinates. -/
namespace MixStream
open FieldStream (Block Tape sample)
section
set_option maxHeartbeats 450000
set_option maxRecDepth 8192

def label {rows positions : Nat} (lo : Nat) :
    Fin rows ⊕ Fin positions ⊕ Fin 14 → ByteArray
  | .inl r => if r.val < lo then "low-output-coordinate".toUTF8 else "high-output-coordinate".toUTF8
  | .inr (.inl _) => "position".toUTF8
  | .inr (.inr _) => "group-start".toUTF8

def schedule (lo rows positions : Nat) :=
  let keys : List (Fin rows ⊕ Fin positions ⊕ Fin 14) :=
    (List.finRange rows).map Sum.inl ++
    (List.finRange positions).map (fun i => Sum.inr (Sum.inl i)) ++
    (List.finRange 14).map (fun i => Sum.inr (Sum.inr i))
  keys.map (label lo)

abbrev Result := Block × Nat × Tape

def check : List ByteArray → List ByteArray → Block → Nat → Tape → Option Result
  | [], [], prev, k, l => some (prev,k,l)
  | name::todo, value::rest, prev, k, l => do
    let (b,next,j,tail) ← sample "sumcheck".toUTF8 name prev k ByteArray.empty l
    if b = value then check todo rest next j tail else none
  | _, _, _, _, _ => none

theorem count (lo rows positions : Nat) :
    (schedule lo rows positions).length = rows + positions + 14 := by
  simp [schedule,Nat.add_assoc]

theorem step {name value : ByteArray} {todo rest : List ByteArray}
    {prev : Block} {k : Nat} {l : Tape} {result : Result} :
    check (name::todo) (value::rest) prev k l = some result ↔
      ∃ next j tail,
        sample "sumcheck".toUTF8 name prev k ByteArray.empty l = some (value,next,j,tail) ∧
        check todo rest next j tail = some result := by
  rw [check]
  simp only [bind,Option.bind_eq_some_iff]
  constructor
  · rintro ⟨⟨b,next,j,tail⟩,ok,h⟩
    dsimp only at h
    split at h
    · subst b; exact ⟨next,j,tail,ok,h⟩
    · contradiction
  · rintro ⟨next,j,tail,ok,h⟩
    exact ⟨(value,next,j,tail),ok,by simpa using h⟩

theorem length {names values : List ByteArray} {prev : Block} {k : Nat}
    {l : Tape} {result : Result} (ok : check names values prev k l = some result) :
    names.length = values.length := by
  induction names generalizing values prev k l with
  | nil => cases values <;> simp_all [check]
  | cons name todo ih =>
    cases values with
    | nil => simp [check] at ok
    | cons value more =>
      obtain ⟨_,_,_,_,h⟩ := step.mp ok
      exact congrArg Nat.succ (ih h)

end
end MixStream
