import PcsReplay

/-! A recursive opener never requests a front-end sumcheck draw.
This lets both parsers use one checkpoint per tile and address. -/
namespace PcsAddresses
open IndexedRoute (Front later)
open PublicCircle (levels)
open PcsFrames PcsLevel
open OracleAddress TranscriptHistory HashDependencies CheckpointCovers
open JointInputs (Read History)
open M31Tower (E16)
open ExpansionMasks (scheme GoodTable)
open OpeningReplay (Queries Width Radius State Bad points nextState)
open RowBindings (Index adjusted candidate coded)
open CircleSteps (Domain)
open CircleSpace (Coeff)
open PublicCircle (embed)
open IndexedSteps (dot)
noncomputable section
set_option maxHeartbeats 900000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512
local instance : Fintype E16 := @Fintype.ofFinite E16 M31Tower.finite


variable {t : Address → Digest} {db more : History} {k : ℕ} {prev : Digest}
    {x : Address} {p : Probe (scheme codec t)}
    {src : ℕ} {l : Fin 3} {d : ℕ} {m u : Fin 4} {n : ℕ}
    {good : GoodTable codec t}

theorem mix {A : Type} {plan : PcsMix.Plan (scheme codec t) A n}
    {todo done : List (Fin n)} {w : Fin n → E16}
    (hit : PcsMix.scan plan x todo done w prev k more = some (.ask p)) : ¬ Front x := by
  induction todo generalizing done w prev k more with
  | nil => simp [PcsMix.scan] at hit
  | cons i todo ih =>
    rw [PcsMix.scan] at hit
    split at hit
    · split at hit
      · next key => exact IndexedRoute.later (by decide : FieldDraw.Phase.batch ≠ .sumcheck) (PcsMix.valid i) key
      · cases hit
    · obtain ⟨⟨_,_,_,_⟩,_,go⟩ := Option.bind_eq_some_iff.mp hit
      exact ih go

theorem row {I : Type} [Fintype I] {e : ℕ} {cols : I → E16}
    {dom : Domain cols d e} {cap : e < 87382} {h : ℕ}
    {source : Reader Address I (Coeff E16 h)} {v : Coeff E16 (d+1+h)}
    {target : E16} {i : ℕ}
    (hit : PcsRows.scan t dom cap x h source v target prev k i more = some (.ask p)) :
    ¬ Front x := by
  induction h generalizing prev k target i more p with
  | zero => simp [PcsRows.scan] at hit
  | succ h ih =>
    rcases more with _|⟨⟨a,b⟩,tail⟩
    · simp [PcsRows.scan] at hit
    rw [PcsRows.scan] at hit
    obtain ⟨_,_,go⟩ := Option.bind_eq_some_iff.mp hit
    split at go
    · contradiction
    split at go
    · split at go
      · next key => exact IndexedRoute.later (by decide : FieldDraw.Phase.reduce ≠ .sumcheck) (PcsRows.label_ok i) key
      · cases go
    obtain ⟨⟨z,_,_,_⟩,_,go⟩ := Option.bind_eq_some_iff.mp go
    obtain ⟨out,next,eq⟩ := Option.bind_eq_some_iff.mp go
    change some (PcsRows.push z out) = some _ at eq
    cases out with
    | ask => exact ih next
    | finish => cases eq

def Outside (t : Address → Digest) (read : Handler t) :=
  ∀ {db x h p}, Runs (scheme codec t) db (read x h) p → ¬ Front x

def NextOutside (t : Address → Digest) (next : State Address E16 m n → Digest → ℕ → Handler t) :=
  ∀ a prev k, Outside t (next a prev k)

theorem barrier {a : State Address E16 m n} {read : PcsBarrier.ReadCandidate t n}
    {next : PcsBarrier.Continue t m} (cont : ∀ z q, Outside t (next z q)) :
    Outside t (PcsBarrier.gate good a read next prev k) := by
  intro db addr more p run
  rcases more with _|⟨⟨y,v⟩,rest⟩
  · rw [PcsBarrier.gate] at run; cases run
  rw [PcsBarrier.gate] at run
  split at run
  · obtain ⟨z,_,hit⟩ := (Kind.root m).fetched.mp run
    match rest with
    | [] =>
      simp only at hit
      split at hit
      · cases hit
      · rename_i q got
        obtain ⟨idx,_⟩ := PcsBarrier.chosen.mp got
        rw [idx.2.2.2]
        exact IndexedRoute.query q.key m v
    | (x,w)::tail =>
      simp only at hit
      split at hit
      · cases hit
      · exact cont _ _ hit
  · cases run

theorem levelOutside {dom : Limits u d} {cap : Radius u < 87382}
    {a : State Address E16 m (d+1+4)} {q : Queries m} {r : Reader4 u}
    {vs : Values t q} {next : Next t u d} (cont : NextOutside t next) :
    Outside t (level dom cap a q r vs next prev k) := by
  intro db addr more p run
  rw [level] at run
  split at run
  · next hit => exact mix hit
  · rw [rows] at run
    split at run
    · next hit => exact row hit
    · exact cont _ _ _ run
    · cases run
  · cases run

theorem step {dom : Limits l.succ d} {cap : Radius l.succ < 87382}
    {next : Next t l.succ d} (cont : NextOutside t next) :
    NextOutside t (PcsTransition.process good src l dom cap next) := by
  intro a prev k
  apply barrier
  intro z q db addr more p run
  match more with
  | [] => rw [PcsTransition.bind] at run; cases run
  | (u,h)::rest =>
    rw [PcsTransition.bind] at run
    split at run
    · obtain ⟨_,_,_,_,_,hit⟩ := PcsSymbols.guarded.mp run
      exact levelOutside cont hit
    · cases run

theorem whole : NextOutside t (PcsReplay.walk good src) := by
  unfold PcsReplay.walk
  apply step
  apply step
  apply step
  intro a prev k
  apply barrier
  intro _ _ _ _ _ _ hit
  cases hit

end
end PcsAddresses
