import GridBytes
import RootStream

/-! Public Llama 3.1 embedding enrollment. Every row occupies a full
leaf, including the zero rows up to the next power of two. -/
namespace EmbeddingStream
open FieldStream (Block)
open QueryStream (Hash)
section
set_option maxHeartbeats 450000
set_option maxRecDepth 8192

def row (x : ByteArray) (i : Nat) (j : Fin 4096) : Fin 65536 :=
  if i < 128256 then Fin.ofNat 65536 (GridBytes.pair x (2*(4096*i+j.val))) else 0

def valid (x : ByteArray) : Bool :=
  x.size == 1050673152 && (List.range 128256).all fun i =>
    (Array.ofFn (row x i)).all (fun u => GridBytes.mag u < 32640)

def message (x : ByteArray) (salt : Nat → Block) (i : Nat) :=
  RootStream.input ⟨12,1,1,4096⟩ 4 i (salt i)
    (Array.ofFn fun j : Fin 4096 => (row x i j).val)

def tree (hash : Hash) (x : ByteArray) (salt : Nat → Block) :=
  RootStream.build hash 17 (message x salt)

def check (hash : Hash) (x : ByteArray) (salt : Nat → Block) (root : Block) : Bool :=
  valid x && decide ((tree hash x salt).1 = [root])

theorem live (x : ByteArray) {i : Nat} (h : i < 128256) (j : Fin 4096) :
    row x i j = Fin.ofNat 65536 (BitWindow.little x (2*(4096*i+j.val)) 2) := by
  simp [row, h, GridBytes.load]

theorem padded (x : ByteArray) {i : Nat} (h : 128256 ≤ i) :
    row x i = fun _ => 0 := by
  funext j
  simp [row, Nat.not_lt.mpr h]

private theorem good {n k : Nat} (v : Nat → Fin k → Fin 65536)
    (ok : ((List.range n).all fun i =>
      (Array.ofFn (v i)).all (fun u => GridBytes.mag u < 32640)) = true)
    (i : Nat) (lt : i < n) (j : Fin k) : GridBytes.mag (v i j) < 32640 := by
  simp only [List.all_eq_true,List.mem_range,Array.all_eq_true,decide_eq_true_eq] at ok
  simpa using ok i lt j.val (by simp)

theorem extent {x : ByteArray} (h : valid x = true) :
    x.size = 1050673152 ∧ ∀ i j, GridBytes.mag (row x i j) < 32640 := by
  obtain ⟨len,ok⟩ := Bool.and_eq_true_iff.mp h
  refine ⟨eq_of_beq len,fun i j => ?_⟩
  by_cases lt : i < 128256
  · exact good (row x) ok i lt j
  · rw [padded x (Nat.le_of_not_gt lt)]
    change GridBytes.mag 0 < 32640
    decide

end
end EmbeddingStream
