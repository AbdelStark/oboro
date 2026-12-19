import MixHash
import ProductInputs

/-! Generate the complete mix prefix from the panel digest.
The unread product and fold suffix stays on its original tape. -/
namespace MixPrefix
open M31Tower (E16)
open MixStream (schedule)
open QueryStream (Hash replay)
open FieldStream (Block Tape)
open ProductEvents (word)
section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {hash : Hash} {names bs : List ByteArray} {prev last : Block}
    {n k fuel : ℕ} {vs : List E16} {log tail : Tape}

private theorem unpack :
    bs.mapM ChallengeFrames.read = some vs ↔ bs = vs.map word := by
  induction bs generalizing vs with
  | nil => cases vs <;> simp
  | cons b bs ih =>
    rw [List.mapM_cons]
    simp only [bind,Option.bind_eq_some_iff]
    constructor
    · rintro ⟨x,h,xs,f,eq⟩
      cases eq
      rw [ChallengeFrames.canonical h,ih.mp f]
      rfl
    · intro h
      cases vs with
      | nil => cases h
      | cons x xs =>
        simp only [List.map_cons,List.cons.injEq] at h
        exact ⟨x,h.1.symm ▸ ChallengeFrames.encoded x,xs,ih.mpr h.2,rfl⟩

def issue (hash : Hash) (names : List ByteArray) (fuel : ℕ) (prev : Block) (n : ℕ) :
    Option (List E16 × Block × ℕ × Tape) := do
  let (bytes,h,i,t) ← MixHash.walk hash names fuel prev n
  return (← bytes.mapM ChallengeFrames.read,h,i,t)

theorem encoded : issue hash names fuel prev n = some (vs,last,k,log) ↔
    MixHash.walk hash names fuel prev n = some (vs.map word,last,k,log) := by
  simp only [issue,bind,Option.bind_eq_some_iff]
  constructor
  · rintro ⟨⟨bytes,h,i,t⟩,ok,zs,valid,eq⟩
    cases eq
    dsimp only at valid
    rw [unpack.mp valid] at ok
    exact ok
  · intro h
    exact ⟨(_,_,_,_),h,vs,unpack.mpr rfl,rfl⟩

theorem consumed (ok : issue hash names fuel prev n = some (vs,last,k,log)) :
    names.length ≤ log.length ∧ log.length ≤ fuel ∧ n+log.length = k ∧
    replay hash log = true ∧
    ∀ suffix, MixInputs.scan names prev n (log++suffix) = some (vs,last,k,suffix) := by
  obtain ⟨lo,hi,endAt,seen,read⟩ := MixHash.generated (encoded.mp ok)
  exact ⟨lo,hi,endAt,seen,fun suffix => (MixInputs.checked ..).mpr (read suffix)⟩

theorem recovered (ok : MixInputs.scan names prev n log = some (vs,last,k,tail))
    (seen : replay hash log = true) (room : k ≤ n+fuel) :
    ∃ prefixLog, log = prefixLog ++ tail ∧
      issue hash names fuel prev n = some (vs,last,k,prefixLog) := by
  obtain ⟨t,eq,pass⟩ := MixHash.recovered ((MixInputs.checked ..).mp ok) seen room
  exact ⟨t,eq,encoded.mpr pass⟩

variable {lo hi pos positions : ℕ} {raw : ByteArray} {z : E16} {a b d : List E16}
    {out : ProductStream.Result}

/-- Recover precisely the calls through the last nonconstant group
coefficient. The next record is still the polynomial absorb. -/
theorem product (ok : ProductInputs.start lo hi pos positions raw prev log =
      some (vs,last,k,tail,z,(a,b,d),out))
    (seen : replay hash log = true) (room : k ≤ 330+fuel) :
    ∃ t, log = t ++ tail ∧
      issue hash (schedule lo (lo+hi) positions) fuel prev 330 = some (vs,last,k,t) ∧
      lo+hi+positions+14 ≤ t.length ∧ 330+t.length = k ∧
      ∀ suffix, MixInputs.scan (schedule lo (lo+hi) positions) prev 330 (t++suffix) =
        some (vs,last,k,suffix) := by
  obtain ⟨len,width,_,scan,_⟩ := ProductInputs.joined ok
  rw [List.length_append,len,width] at scan
  obtain ⟨t,eq,run⟩ := recovered scan seen room
  obtain ⟨lower,_,stop,_,next⟩ := consumed run
  rw [MixStream.count] at lower
  exact ⟨t,eq,run,lower,stop,next⟩

end
end MixPrefix
