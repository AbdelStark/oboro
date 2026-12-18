import ParcelStream
import CellReplay
import SuffixWire

/-! No caller-supplied split between siblings, salts and compact cells.
The derived geometry supplies the parameters of the existing wire code. -/
namespace ParcelReplay
open FieldStream (Block Tape)
open CellStream (Shape)
open CellReplay (join layout wire)
open ParcelStream (Parcel blocks)
open ChallengeFrames (digest)
open ChallengeReplay (log)
open WireOctets (view)
open JointInputs (History)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

theorem rejoin (b : ByteArray) (o m : Nat) (room : o + m*64 ≤ b.size) :
    join (List.ofFn (blocks b o m room)) = b.extract o (o + m*64) := by
  induction m generalizing o with
  | zero =>
    rw [List.ofFn_zero,join,eq_comm,ByteArray.extract_eq_empty_iff]
    omega
  | succ m ih =>
    rw [List.ofFn_succ,join]
    have fits : o+64 + m*64 ≤ b.size := by omega
    have shift : (fun i : Fin m => blocks b o (m+1) room i.succ) =
        blocks b (o+64) m fits := by
      funext i
      apply Subtype.ext
      simp only [blocks,Fin.val_succ]
      congr 1 <;> omega
    rw [shift,ih]
    change b.extract o (o+64) ++ b.extract (o+64) (o+64+m*64) = _
    rw [ByteArray.extract_append_extract,Nat.min_eq_left (by omega),Nat.max_eq_right (by omega)]
    congr 1
    omega

theorem bytes (b : ByteArray) (s : ℕ) (js : List ℕ) (leaves : Tape)
    (valid : (s+js.length)*64 ≤ b.size ∧ leaves.length = js.length) :
    let p := ParcelStream.read b s js leaves valid
    wire p.todo p.cols p.payload = b := by
  simp only [wire,ParcelStream.read]
  rw [rejoin,rejoin,Nat.zero_add,← Nat.add_mul]
  rw [ByteArray.extract_append_extract,Nat.min_eq_left (by omega),Nat.max_eq_right valid.1,
    ByteArray.extract_append_extract,Nat.min_eq_left (by omega),Nat.max_eq_right (by omega),
    ByteArray.extract_zero_size]

variable {h : ℕ} {db : History} {src n : ℕ} {root : Block} {raw : List ℕ}
    {b : ByteArray} {leaves l : Tape} {p : Parcel (FoldStream.plan raw).length}

def plan (s : Shape) (n : ℕ) (raw : List ℕ) : SuffixWire.Plan :=
  ⟨PathCount.siblings n (FoldStream.plan raw),(FoldStream.plan raw).length,s.sent⟩

theorem size (s : Shape) (n : ℕ) (raw : List ℕ) :
    (SuffixWire.parcel (plan s n raw)).size = 8*ParcelStream.span s n raw := by
  simp only [SuffixWire.parcel,plan,SuffixWire.segment,ParcelStream.span]
  omega

theorem recovered {s : Shape} (ok : ParcelStream.check s src n root raw b leaves l = some p) :
    wire p.todo p.cols p.payload = b ∧ p.todo.length = (plan s n raw).siblings ∧
    CellStream.check s src n root raw p.todo p.cols p.payload leaves l = some () := by
  obtain ⟨check,⟨valid,eq⟩,count,_,_⟩ := ParcelStream.confirmed ok
  exact ⟨eq.symm ▸ bytes _ _ _ _ valid,count,check⟩

theorem accepted (a : BaseColumns.Shape h) (seen : log leaves ⊆ db) (sub : log l ⊆ db)
    (ok : ParcelStream.check (layout a) src n root raw b leaves l = some p) :
    ∃ data : SuffixWire.Data (plan (layout a) n raw),
      CompactPaths.Accepted db src n (digest root) (FoldStream.plan raw)
        (fun i => (p.cols i).index) a.cell (view b) data := by
  obtain ⟨same,count,check⟩ := recovered ok
  have auth := CellReplay.accepted a seen sub check
  rw [same] at auth
  unfold SuffixWire.Data
  rw [← count]
  exact ⟨_,auth⟩

theorem successor (seen : log leaves ⊆ db) (sub : log l ⊆ db)
    (ok : ParcelStream.check (layout CellReplay.folded) src n root raw b leaves l = some p) :
    ∃ data : SuffixWire.Data (plan (layout CellReplay.folded) n raw),
      CompactPaths.Accepted db src n (digest root) (FoldStream.plan raw)
        (fun i => (p.cols i).index) (id : (Fin (16*16) → M31Tower.F) → (Fin (16*16) → M31Tower.F))
        (view b) data := by
  obtain ⟨d,auth⟩ := accepted CellReplay.folded seen sub ok
  rw [CellReplay.full] at auth
  exact ⟨d,auth⟩

end
end ParcelReplay
