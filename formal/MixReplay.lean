import MixStream
import ChallengeReplay
import MixGrammar

/-! A complete ordered byte scan supplies the assignment used by
the indexed product argument. The returned suffix is not charged. -/
namespace MixReplay
open GroupedPoint (Challenges Cells)
open M31Tower (E16)
open ChallengeFrames (digest)
open ChallengeReplay (fits log)
open FieldStream (Block Tape store)
open MixGrammar (indexed order Sent)
noncomputable section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {rows positions : ℕ} {prev last : Block} {s j : ℕ} {l tail : Tape}

theorem label (lo : ℕ) (i : Challenges rows (Fin positions)) :
    WireOctets.view (MixStream.label lo i) = MixGrammar.labels lo i := by
  rcases i with r|p|g
  · rw [MixStream.label,MixGrammar.labels]
    split <;> decide +kernel
  · rw [MixStream.label,MixGrammar.labels]; decide +kernel
  · rw [MixStream.label,MixGrammar.labels]; decide +kernel

def values (x : Challenges rows (Fin positions) → E16)
    (indices : List (Challenges rows (Fin positions))) :=
  indices.map fun i => store (FieldDraw.encode (x i))

theorem scan (lo : ℕ) (d : Cells rows (Fin positions) → E16)
    (x : Challenges rows (Fin positions) → E16)
    (is : List (Challenges rows (Fin positions))) (room : fits l)
    (ok : MixStream.check (is.map (MixStream.label lo)) (values x is) prev s l =
      some (last,j,tail)) :
    ∃ used : Tape, l = used ++ tail ∧ j = s + used.length ∧ is.length ≤ used.length ∧
      Sent (indexed lo d) x is (log used) (digest prev) s (digest last) j := by
  induction is generalizing prev s l with
  | nil =>
    change some (prev,s,l) = some (last,j,tail) at ok
    simp only [Option.some.injEq,Prod.mk.injEq] at ok
    obtain ⟨rfl,rfl,rfl⟩ := ok
    exact ⟨[],rfl,rfl,le_refl _,.nil⟩
  | cons i todo ih =>
    obtain ⟨next,k,rest,sampled,more⟩ := MixStream.step.mp ok
    obtain ⟨front,split⟩ := ChallengeReplay.suffix sampled
    change front ++ rest = l at split
    subst l
    have round := (ChallengeReplay.round_iff (phase := .sumcheck) (label := MixStream.label lo i)
      (prev := prev) (seq := s) (taken := front) (rest := rest) (answer := next)
      (j := k) (z := x i) room).mp sampled
    rw [label] at round
    have len : k = s + front.length := by
      simpa only [log,List.length_map] using FieldDraw.counters round.frames
    have nonempty : front ≠ [] := fun h => round.nonempty (by rw [h];rfl)
    obtain ⟨later,eq,ctr,h,done⟩ := ih
      (fun z hz => room z (List.mem_append_right front hz)) more
    refine ⟨front++later,by rw [eq,List.append_assoc],?_,?_,?_⟩
    · rw [ctr,len,List.length_append,Nat.add_assoc]
    · have := List.length_pos_of_ne_nil nonempty
      rw [List.length_cons,List.length_append]
      omega
    · rw [show log (front++later) = log front ++ log later by simp only [log,List.map_append]]
      exact .cons round done

theorem sent (lo : ℕ) (d : Cells rows (Fin positions) → E16)
    (x : Challenges rows (Fin positions) → E16) (room : fits l)
    (ok : MixStream.check (MixStream.schedule lo rows positions) (values x (order rows positions))
      prev 330 l = some (last,j,[])) :
    Sent (indexed lo d) x (order rows positions) (log l) (digest prev) 330 (digest last) j ∧
    j = 330 + l.length ∧ rows+positions+14 ≤ l.length := by
  obtain ⟨used,e,h,n,done⟩ := scan lo d x (order rows positions) room ok
  rw [List.append_nil] at e
  rw [MixGrammar.length] at n
  subst l
  exact ⟨done,h,n⟩

end
end MixReplay
