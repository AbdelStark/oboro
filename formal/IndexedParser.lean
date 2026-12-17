import Handoff

/-! One parser per public tile, from its joint header through
the last PCS query. -/
namespace IndexedParser
open Handoff (Claim)
open PcsLevel (Installed)
open ExpansionMasks (GoodTable)
open OracleAddress TranscriptHistory HashDependencies CheckpointCovers JointInputs JointPrefix
open ProductGrammar (Round)
open M31Tower (E16)
open TableShape (Assignment Model geometry)
open ExpansionMasks (scheme)
open IndexedSteps (dot)
open CircleSpace (Coeff)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

abbrev SourceId := Fin 336 → ℕ

variable {t : Address → Digest} {db past h : History} {prev : Digest}
    {f : Decode} {tile : Fin 336} {e : Dispute} {claim : Claim}
    {bs : List Bytes} {rs : List Request} {src : SourceId}
    {good : GoodTable codec t} {x : Address} {p : Probe (scheme codec t)}

def pcs (good : GoodTable codec t) (src : SourceId) (f : Decode) : Grammar t :=
  fun i x log =>
    let head := log.take 331
    match check head with
    | none => .fail
    | some (requests,ending) => gather requests fun bs =>
        match f i head bs with
        | none => .fail
        | some e =>
          match Handoff.parse e ending (log.drop 331) with
          | none => .fail
          | some (c,tail) =>
            PcsReplay.walk good (src i) c.initial c.digest c.seq x tail

def grammar (good : GoodTable codec t) (src : SourceId) (f : Decode) :=
  IndexedRoute.route f (pcs good src f)

theorem ready (ok : check past = some (rs,prev))
    (seen : List.Forall₂ (Attached db) rs bs)
    (dec : f tile past bs = some e)
    (sent : Handoff.Sent e prev claim) :
    Installed (grammar good src f) tile db (past ++ claim.log)
      (PcsReplay.walk good (src tile) claim.initial claim.digest claim.seq) := by
  intro more addr probe mem hit
  rw [List.append_assoc] at mem ⊢
  obtain ⟨sub,_⟩ := List.append_subset.mp mem
  obtain ⟨len,_,_,_,bounds⟩ := entry t sub ok
  have access := JointInputs.localize (t := t) (x := addr) seen (by
    intro r hr
    obtain ⟨small,⟨a,u⟩,⟨b,v⟩⟩ := bounds r hr
    exact ⟨small,⟨⟨a,sub u⟩,⟨b,sub v⟩⟩⟩)
  have cut : ¬ IndexedRoute.Front addr := PcsAddresses.whole _ _ _ hit
  rw [grammar,IndexedRoute.pcs_only _ _ _ cut]
  unfold pcs
  simp only [← len,List.take_left,List.drop_left,ok]
  refine gather_iff.mpr ⟨bs,access,?_⟩
  have boundary := Handoff.parsed.mpr (And.intro sent (rfl : claim.log ++ more = _))
  simp only [dec,boundary]
  exact hit

theorem before (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (path : Prefix (scheme codec t) first (slice (scheme codec t) db x) x h)
    (run : Runs (scheme codec t) (slice (scheme codec t) db x) (grammar good src f tile x h) p) :
    Replay (parser (grammar good src f)) db (p.pre db) := by
  rcases IndexedRoute.before path run with ⟨_,check⟩ | done
  · have cut := slice_sub (scheme codec t) db x
    have sub := List.Subset.trans (visible path) (List.Subset.trans
      (slice_sub (scheme codec t) _ x) cut)
    have hit := Runs.grow _ check cut
    unfold pcs at hit
    dsimp only at hit
    split at hit
    · cases hit
    rename_i rs ending ok
    obtain ⟨bs,seen,result⟩ := gather_iff.mp hit
    split at result
    · cases result
    rename_i e dec
    split at result
    · cases result
    rename_i c tail eq
    obtain ⟨sent,boundary⟩ := Handoff.parsed.mp eq
    have head := List.Subset.trans (List.take_subset 331 h) sub
    have rest := List.Subset.trans (List.drop_subset 331 h) sub
    rw [boundary] at rest
    obtain ⟨left,right⟩ := List.append_subset.mp rest
    obtain ⟨bad,ch⟩ := Handoff.replay (pcs := pcs good src f) head ok seen dec left sent
    exact PcsReplay.beforeInitial fn safe c.coefficients c.weights c.reported ch
      (ready ok seen dec sent) bad right result
  · exact done

/-- A false local computation accepted by the typed public checker.
The decoder obtains this discrepancy from earlier bound inputs. -/
def Trace (t : Address → Digest) (src : SourceId) (f : Decode) (db : History) :=
  ∃ tile past rs prev bs e claim, past ⊆ db ∧ check past = some (rs,prev) ∧
    List.Forall₂ (Attached db) rs bs ∧ f tile past bs = some e ∧
    Handoff.Sent e prev claim ∧ claim.log ⊆ db ∧
    PcsReplay.Sent t db (src tile) claim.initial claim.digest claim.seq

theorem after (fn : Functional db) (safe : ¬ (scheme codec t).Collides db)
    (trace : Trace t src f db) :
    Replay (parser (grammar good src f)) db False := by
  obtain ⟨tile,past,rs,prev,bs,e,c,sub,ok,seen,dec,sent,mem,endMsg⟩ := trace
  obtain ⟨bad,ch⟩ := Handoff.replay (pcs := pcs good src f) sub ok seen dec mem sent
  exact PcsReplay.complete fn safe c.coefficients c.weights c.reported ch
    (ready ok seen dec sent) bad endMsg

open Cslib.Crypto.QROM Cslib.Quantum
open scoped BigOperators

theorem uniqueEntries (D : OracleDB Address Digest) : Functional (entries D) := by
  intro a ha b hb same
  obtain ⟨i,_,rfl⟩ := List.mem_map.mp ha
  obtain ⟨j,_,rfl⟩ := List.mem_map.mp hb
  change i = j at same
  subst j
  rfl

variable {W : Type} [Fintype W]

open Classical in
theorem uniqueLog (B : Expose.Trial Address W) (saved : Expose.Log Address W)
    (j : Fin Calls) (auth : Authentic B Calls saved) {h : Address → Digest}
    {a : Address × Digest × W} (hit : (B.runAt addStep h Calls).ofLp a ≠ 0) :
    Functional (retained saved j a) := by
  have real (b) (mem : b ∈ retained saved j a) : h b.1 = b.2 := by
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp mem
    unfold Expose.trimmed
    split
    · exact auth _ _ hit j
    · exact auth _ _ hit i
  intro u hu v hv eq
  exact (real u hu).symm.trans ((congrArg h eq).trans (real v hv))

open Classical in
/-- The outstanding verifier reduction has an explicit target. It
must supply a false accepted message trace on a collision-free log.
There are no parser, challenge placement or probe obligations here. -/
theorem conditional (B : Expose.Trial Address W) (saved : Expose.Log Address W)
    (j : Fin Calls) (win : Address × Digest × W → Prop)
    (src : SourceId) (f : Decode)
    (init : ‖B.init‖ ≤ 1) (auth : Authentic B Calls saved)
    (startRecorded : ∀ h a, (B.runAt addStep h Calls).ofLp a ≠ 0 → (saved j a).1 = initial)
    (interpret : ∀ t, GoodTable codec t → ∀ h a,
      (B.runAt addStep (Expose.patch (ExpansionMasks.exposed codec) t h) Calls).ofLp a ≠ 0 →
      win a → ¬ Expose.collision saved a → ¬ (scheme codec t).Collides (retained saved j a) →
      Trace t src f (retained saved j a)) :
    (𝔼 h : Address → Digest, Expose.chance B win h) < 1 / 2^179 := by
  refine OracleAddress.joint B saved j win init auth startRecorded ?_
  intro t good
  refine ⟨grammar good src f,?_,?_⟩
  · intro D x _ clear i history p path run
    exact before (uniqueEntries D) (fun clash => clear (.inl clash)) path run
  · intro h a hit won clean
    by_cases clash : (scheme codec t).Collides (retained saved j a)
    · exact .inl clash
    exact .inr (after (uniqueLog B saved j auth hit) clash
      (interpret t good h a hit won clean clash))

end
end IndexedParser
