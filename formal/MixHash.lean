import FieldHash
import MixStream

/-! The scheduler consumes one label per field, without resetting
the hash counter or granting a new budget on a partial draw. -/
namespace MixHash
open FieldStream (Block Tape)
open QueryStream (Hash replay)
open MixStream (check)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192

variable {hash : Hash} {names values : List ByteArray} {prev last : Block}
    {n k fuel : Nat} {log tail : Tape}

def walk (hash : Hash) : List ByteArray → Nat → Block → Nat →
    Option (List ByteArray × Block × Nat × Tape)
  | [], _, prev, n => some ([],prev,n,[])
  | name::todo, fuel, prev, n => do
    let (b,next,i,used) ← FieldHash.draw hash "sumcheck".toUTF8 name fuel prev n .empty
    let (bs,last,k,rest) ← walk hash todo (fuel-used.length) next i
    return (b::bs,last,k,used++rest)

theorem generated (ok : walk hash names fuel prev n = some (values,last,k,log)) :
    names.length ≤ log.length ∧ log.length ≤ fuel ∧ n+log.length = k ∧
    replay hash log = true ∧
    ∀ suffix, check names values prev n (log++suffix) = some (last,k,suffix) := by
  induction names generalizing prev n fuel values log with
  | nil =>
    cases ok
    simp [replay,check]
  | cons name todo ih =>
    rw [walk] at ok
    simp only [bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨b,next,i,used⟩,draw,⟨bs,t,j,rest⟩,more,eq⟩ := ok
    cases eq
    dsimp only at more
    obtain ⟨pos,cap,first,_,seen,read⟩ := FieldHash.generated draw
    obtain ⟨lo,hi,final,played,continue_⟩ := ih more
    dsimp only at final played lo hi
    simp only [List.length_cons,List.length_append,QueryStream.appended,seen,Bool.true_and]
    refine ⟨by omega,by omega,by omega,played,?_⟩
    intro suffix
    rw [List.append_assoc]
    exact MixStream.step.mpr ⟨_,_,_,read _,continue_ suffix⟩

theorem monotone (ok : check names values prev n log = some (last,k,tail)) : n ≤ k := by
  induction names generalizing values prev n log with
  | nil => cases values <;> cases ok <;> exact Nat.le_refl _
  | cons name todo ih =>
    cases values with
    | nil => cases ok
    | cons b bs =>
      obtain ⟨_,_,_,draw,more⟩ := MixStream.step.mp ok
      exact Nat.le_trans (Nat.le_of_lt (FieldHash.later draw)) (ih more)

theorem recovered (ok : check names values prev n log = some (last,k,tail))
    (seen : replay hash log = true) (room : k ≤ n+fuel) :
    ∃ prefixLog, log = prefixLog ++ tail ∧
      walk hash names fuel prev n = some (values,last,k,prefixLog) := by
  induction names generalizing prev n log values fuel with
  | nil =>
    cases values <;> cases ok
    exact ⟨[],rfl,rfl⟩
  | cons name todo ih =>
    cases values with
    | nil => cases ok
    | cons b bs =>
      obtain ⟨next,i,rest,draw,more⟩ := MixStream.step.mp ok
      obtain ⟨used,rfl,h⟩ := FieldHash.recovered draw seen (Nat.le_trans (monotone more) room)
      have counter := (FieldHash.generated h).2.2.1
      rw [QueryStream.appended,Bool.and_eq_true] at seen
      obtain ⟨u,rfl,good⟩ := ih more seen.2 (fuel := fuel-used.length) (by omega)
      refine ⟨used++u,(List.append_assoc ..).symm,?_⟩
      rw [walk]
      simp only [bind,Option.bind_eq_some_iff]
      exact ⟨(_,_,_,_),h,(_,_,_,_),good,rfl⟩

end
end MixHash
