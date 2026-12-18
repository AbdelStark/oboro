import PathCount
import CellStream

/-! Read one compact parcel from contiguous bytes. The indices determine
both digest runs. No shape counts are taken from the path log. -/
namespace ParcelStream
open FieldStream (Block Tape)
open CellStream (Column Shape)
section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

def blocks (b : ByteArray) (o m : Nat) (room : o + m*64 ≤ b.size)
    (i : Fin m) : Block :=
  ⟨b.extract (o + i.val*64) (o + (i.val+1)*64),by rw [ByteArray.size_extract]; omega⟩

structure Parcel (m : Nat) where
  todo : List Block
  cols : Fin m → Column
  payload : ByteArray

def read (b : ByteArray) (s : Nat) (js : List Nat) (leaves : Tape)
    (valid : (s+js.length)*64 ≤ b.size ∧ leaves.length = js.length) : Parcel js.length :=
  let keys := js.toArray
  let tape := leaves.toArray
  ⟨List.ofFn (blocks b 0 s (by omega)),
    fun i => ⟨keys[i.val]'(by simp [keys]),
      blocks b (s*64) js.length (by omega) i,
      tape[i.val]'(by simp [tape,valid.2]) |>.2⟩,
    b.extract ((s+js.length)*64) b.size⟩

def span (s : Shape) (n : Nat) (raw : List Nat) : Nat :=
  let js := FoldStream.plan raw
  (PathCount.siblings n js + js.length)*64 + (js.length*s.sent*31+7)/8

def check (s : Shape) (src n : Nat) (root : Block) (raw : List Nat)
    (b : ByteArray) (leaves l : Tape) : Option (Parcel (FoldStream.plan raw).length) := do
  guard (0 < n ∧ n ≤ 30 ∧ raw ≠ [] ∧ raw.all (· < 2^n))
  let js := FoldStream.plan raw
  let k := PathCount.siblings n js
  if valid : (k + js.length)*64 ≤ b.size ∧ leaves.length = js.length then
    let p := read b k js leaves valid
    CellStream.check s src n root raw p.todo p.cols p.payload leaves l
    return p
  else none

theorem confirmed {s : Shape} {src n : Nat} {root : Block} {raw : List Nat}
    {b : ByteArray} {leaves l : Tape} {p : Parcel (FoldStream.plan raw).length}
    (ok : check s src n root raw b leaves l = some p) :
    CellStream.check s src n root raw p.todo p.cols p.payload leaves l = some () ∧
    (∃ h, p = read b (PathCount.siblings n (FoldStream.plan raw)) (FoldStream.plan raw)
      leaves h) ∧ p.todo.length = PathCount.siblings n (FoldStream.plan raw) ∧
    l.length = PathCount.parents n (FoldStream.plan raw) ∧
    b.size = span s n raw := by
  simp only [check,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨⟩,_,h⟩ := ok
  split at h
  · rename_i valid
    obtain ⟨⟨⟩,result,done⟩ := (Option.bind_eq_some_iff.mp h)
    cases done
    obtain ⟨_,_,_,xs,packed,path,_⟩ := CellStream.confirmed result
    have length := (CellStream.decoded packed).2.1
    have counts := (PathCount.exact_counts path).2.1
    refine ⟨result,⟨valid,rfl⟩,?_,counts,?_⟩
    · simp [read]
    · simp only [read,ByteArray.size_extract,Nat.min_self] at length
      unfold span
      dsimp only
      omega
  · contradiction

end
end ParcelStream
