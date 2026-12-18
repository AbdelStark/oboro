import BitWindow

/-! Byte implementation of the public Ext16 challenge sampler with zero grind.
The answer type is a complete SHA-512 block. A short log fails. -/
namespace FieldStream
open BitWindow
section
set_option maxHeartbeats 420000
set_option maxRecDepth 8192

def put (n x : Nat) : ByteArray :=
  ⟨(List.ofFn fun i : Fin n => (x >>> (8*i.val)).toUInt8).toArray⟩

abbrev Block := {b : ByteArray // b.size = 64}
abbrev Tape := List (ByteArray × Block)
abbrev Result := ByteArray × Block × Nat × Tape

def part (b : ByteArray) := put 8 b.size ++ b

def frame (domain label : ByteArray) (prev : Block) (seq : Nat) :=
  prev.val ++ put 8 (seq+1) ++ part "field".toUTF8 ++ part label ++
    part (domain ++ put 8 16 ++ put 8 0)

def words (b : Block) :=
  List.ofFn fun i : Fin 16 => little b.val (4*i.val) 4

def candidate (x : Nat) :=
  let v := x &&& 2147483647
  if v < 2147483647 then some v else none

def fill : ByteArray → List Nat → ByteArray
  | buf, [] => buf
  | buf, word::rest =>
    match candidate word with
    | none => fill buf rest
    | some v =>
      let next := buf ++ put 4 v
      if next.size == 64 then next else fill next rest

def sample (domain label : ByteArray) : Block → Nat → ByteArray → Tape → Option Result
  | _, _, _, [] => none
  | prev, seq, pending, (input,answer)::tail =>
    if seq+1 < 2^64 ∧ input = frame domain label prev seq then
      let buf := fill pending (words answer)
      if buf.size < 64 then sample domain label answer (seq+1) buf tail
      else some (buf,answer,seq+1,tail)
    else none

def store : List Nat → ByteArray
  | [] => ByteArray.empty
  | x::xs => put 4 x ++ store xs

theorem put_size (n x : Nat) : (put n x).size = n := by simp [ByteArray.size,put]

theorem store_size (xs : List Nat) : (store xs).size = 4*xs.length := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => rw [store,ByteArray.size_append,put_size,ih,List.length_cons]; omega

theorem extend (xs ys : List Nat) : store (xs ++ ys) = store xs ++ store ys := by
  induction xs with
  | nil => rw [List.nil_append,store,ByteArray.empty_append]
  | cons _ _ ih => rw [List.cons_append,store,store,ih,ByteArray.append_assoc]

theorem one (xs : List Nat) (v : Nat) : store xs ++ put 4 v = store (xs ++ [v]) := by
  rw [extend,store,store,ByteArray.append_empty]

theorem stop {xs : List Nat} (full : xs.length = 16) (tail : List Nat) :
    (xs ++ tail).take 16 = xs := by simpa only [full] using List.take_left (l₁ := xs) (l₂ := tail)

/-- Rejection skips one input word. Exactly the first sixteen accepted
limbs survive, with no reads past the end of the last block. -/
theorem fill_eq {pending : List Nat} (short : pending.length < 16) (xs : List Nat) :
    fill (store pending) xs = store ((pending ++ xs.filterMap candidate).take 16) := by
  induction xs generalizing pending with
  | nil =>
    rw [fill,List.filterMap_nil,List.append_nil,List.take_of_length_le (by omega)]
  | cons x xs ih =>
    rw [fill,List.filterMap_cons]
    cases h : candidate x with
    | none => exact ih short
    | some v =>
      simp only [one,store_size,List.length_append,List.length_cons,List.length_nil,beq_iff_eq]
      have move : pending ++ v :: xs.filterMap candidate =
          (pending ++ [v]) ++ xs.filterMap candidate := by rw [List.append_assoc]; rfl
      rw [move]
      split
      · rw [stop (by rw [List.length_append]; simp; omega)]
      · exact ih (by rw [List.length_append]; simp; omega)

theorem counter {domain label : ByteArray} {prev answer : Block} {pending : ByteArray}
    {input : ByteArray} {tail : Tape} {i : Nat} (h : 2^64 ≤ i+1) :
    sample domain label prev i pending ((input,answer)::tail) = none := by
  rw [sample,ite_eq_right (fun w => Nat.not_lt_of_ge h w.1)]

end
end FieldStream
