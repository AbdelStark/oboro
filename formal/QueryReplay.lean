import QueryStream
import SuffixReplay

/-! A single record of the panel, transcript and regenerated path
queries supplies all the corresponding receipt log obligations. -/
namespace QueryReplay
open FieldStream (Block Tape)
open QueryStream (Hash Level Paths replay history)
open DrawStream (trace Draws)
open ChallengeReplay (log fits)
open SuffixReplay (Logged)
open JointInputs (History)
noncomputable section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192

variable {hash : Hash} {p : Paths hash} {db : History} {rows events : Tape}

theorem split (x y : Tape) : log (x ++ y) ⊆ db ↔ log x ⊆ db ∧ log y ⊆ db := by
  simp only [log,List.map_append,List.append_subset]

theorem recorded (d : Draws) (valid : replay hash (rows ++ events) = true)
    (mem : log (history rows events p) ⊆ db) :
    fits rows ∧ fits events ∧ log rows ⊆ db ∧ log events ⊆ db ∧
    Logged db (trace d.a p.a.path) ∧ Logged db (trace d.b p.b.path) ∧
    Logged db (trace d.c p.c.path) ∧ Logged db (trace d.d p.d.path) := by
  have room := QueryStream.played.mp valid
  simp only [history,Paths.calls,Level.calls,split] at mem
  obtain ⟨⟨a,b⟩,⟨c,e⟩,f,g⟩ := mem
  exact ⟨fun x h => (room x (List.mem_append_left _ h)).1,
    fun x h => (room x (List.mem_append_right _ h)).1,a,b,c,e,f,g⟩

theorem upper (xs : List ℕ) : (PathCount.upper xs).length ≤ xs.length := by
  cases xs with
  | nil => simp [PathCount.upper]
  | cons i xs =>
    rw [PathCount.upper,List.length_cons]
    have ih := upper (PathCount.rest i xs)
    have less := PathCount.shorter i xs
    omega
termination_by xs.length
decreasing_by exact PathCount.shorter i xs

theorem parents (n : ℕ) (xs : List ℕ) : PathCount.parents n xs ≤ n * xs.length := by
  induction n generalizing xs with
  | zero => simp [PathCount.parents]
  | succ n ih =>
    rw [PathCount.parents,Nat.succ_mul]
    have sub := upper xs
    have le := (ih _).trans (Nat.mul_le_mul_left n sub)
    dsimp only
    omega

theorem plan (xs : List ℕ) : (FoldStream.plan xs).length ≤ xs.length := by
  rw [FoldStream.plan,List.length_mergeSort]
  exact List.eraseDups_sublist.length_le

def limit (k : Fin 4) := (IndexStream.width k+1)*(8*IndexStream.whole k + IndexStream.tail k)

theorem part {s : CellStream.Shape} {src : ℕ} {k : Fin 4} {h : Block}
    {xs : List ℕ} {u : Level hash} {b t : ByteArray}
    (ok : SuffixStream.part s src k h (trace xs u.path) b = some t) :
    u.calls.length ≤ limit k := by
  obtain ⟨_,_,_,read,len⟩ := SuffixStream.parcel ok
  obtain ⟨_,⟨size,_⟩,_,count,_⟩ := ParcelStream.confirmed read
  change xs.length = _ at len
  change u.path.2.length = PathCount.parents (IndexStream.width k) (FoldStream.plan xs) at count
  have leaves : u.path.1.length = (FoldStream.plan xs).length := size.2
  rw [Level.calls,List.length_append,leaves,count,limit,← len]
  refine le_trans (Nat.add_le_add_left (parents _ _) _) ?_
  rw [Nat.add_comm,← Nat.succ_mul]
  exact Nat.mul_le_mul_left _ (plan xs)

theorem bound {s : CellStream.Shape} {src r : ℕ} {h : Block} {ds : Draws} {body : ByteArray}
    (ok : SuffixStream.check r s src h (trace ds.a p.a.path) (trace ds.b p.b.path)
      (trace ds.c p.c.path) (trace ds.d p.d.path) body = some ()) :
    p.calls.length ≤ 69000 := by
  obtain ⟨_,_,_,_,suffix⟩ := SuffixStream.checked ok
  obtain ⟨_,_,_,_,_,_,_,a,b,c,_,d⟩ := SuffixStream.finished suffix
  obtain ⟨_,_,_,first,_⟩ := SuffixStream.stepped a
  obtain ⟨_,_,_,second,_⟩ := SuffixStream.stepped b
  obtain ⟨_,_,_,third,_⟩ := SuffixStream.stepped c
  simp only [Paths.calls,List.length_append]
  exact Nat.add_le_add (Nat.add_le_add (part first) (part second))
    (Nat.add_le_add (part third) (part d))

end
end QueryReplay
