import PcsAddresses

/-! A deterministic boundary between the terminal product check and
the opening. Only records in the consumed prefix are read here. -/
namespace Handoff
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

variable {t : Address → Digest} {db past h : History} {k : ℕ} {prev last : Digest}
    {f : Decode} {tile : Fin 336} {pcs : Grammar t} {e : Dispute}
    {bs : List Bytes} {rs : List Request}

structure Claim where
  log : History
  coefficients : Coeff E16 18
  weights : Coeff E16 18
  reported : E16
  digest : Digest
  seq : ℕ

def Claim.initial (c : Claim) :=
  PcsReplay.start c.coefficients c.weights c.reported

def Claim.wrong (c : Claim) := c.reported ≠ dot c.weights c.coefficients

def shift {n : ℕ} (width : n = 18) (a : Coeff E16 n) : Coeff E16 18 :=
  width ▸ a

theorem transfer {n : ℕ} (width : n = 18) (a v : Coeff E16 n) (r : E16) :
    r ≠ dot v a → r ≠ dot (shift width v) (shift width a) := by
  subst n
  exact id

structure Boundary (e : Dispute) where
  lo : List E16
  hi : List E16
  pos : List E16
  z : E16
  model : Model e.positions e.width (Fin e.ranks) (geometry lo hi pos)
  agree : TerminalGrammar.Matches lo hi pos model e
  width : e.width+lo.length = 18

variable {b c : Boundary e}

def Boundary.claim (b : Boundary e) (log : History) (r : E16) (w : Digest) (j : ℕ) : Claim :=
  ⟨log,shift b.width (ProductReplay.weights b.lo b.hi b.z b.model.w),
    shift b.width (ProductReplay.vector b.lo b.pos b.z b.model.inputs),r,w,j⟩

def Boundary.zs (b : Boundary e) := (b.lo++b.hi)++b.pos

theorem low (b : Boundary e) : b.lo.length = e.low := by
  simpa only [zeros,List.length_replicate] using b.agree.1

theorem high (b : Boundary e) : b.hi.length = e.high := by
  simpa only [zeros,List.length_replicate] using b.agree.2.1

theorem positions (b : Boundary e) : b.pos.length = e.pos := by
  simpa only [zeros,List.length_replicate] using b.agree.2.2.1

theorem boundaryEq (same : b.zs = c.zs) (z : b.z = c.z) : b = c := by
  have n : (b.lo++b.hi).length = (c.lo++c.hi).length := by simp [low,high]
  obtain ⟨both,pos⟩ := List.append_inj same n
  obtain ⟨lo,hi⟩ := List.append_inj both ((low b).trans (low c).symm)
  have he := b.agree.2.2.2.2.2.2.trans c.agree.2.2.2.2.2.2.symm
  cases b
  cases c
  simp only at lo hi pos z he
  subst_vars
  rfl

def Boundary.array (b : Boundary e) := TerminalGrammar.array b.lo b.hi b.pos b.model
def Boundary.factor (b : Boundary e) := TerminalGrammar.factor b.lo b.hi b.pos b.model

inductive Sent (e : Dispute) (prev : Digest) : Claim → Prop where
  | intro (b : Boundary e) (mixLog used log : History)
      (c h w last out : Digest) (s j m : ℕ) (u a : Address) (r value : E16)
      (v : PointGrammar.Words) (x : Assignment (geometry b.lo b.hi b.pos) e.positions)
      (streams : MixGrammar.Sent
        (MixGrammar.indexed b.lo.length (PointGrammar.errors (b.array 0))) x
        (MixGrammar.order (b.lo++b.hi).length e.positions) mixLog prev 330 c s)
      (msg : PointGrammar.word c s u = some v) (middle : PointGrammar.Middle (b.array x) v)
      (round : Round .sumcheck PointGrammar.label h (s+1) used b.z last j)
      (sent : ProductGrammar.Sent log last j b.zs
        ((PointGrammar.polynomial v).eval b.z) value out m)
      (endMsg : TerminalGrammar.Terminal out m a r)
      (accepted : OpeningReplay.Accepted value (b.factor x b.z) r) :
      Sent e prev (b.claim (mixLog ++ (u,h)::(used ++ log) ++ [(a,w)]) r w (m+1))

variable {claim other : Claim}

theorem replay (sub : past ⊆ db) (ok : JointPrefix.check past = some (rs,prev))
    (seen : List.Forall₂ (Attached db) rs bs)
    (dec : f tile past bs = some e)
    (members : claim.log ⊆ db) (sent : Sent e prev claim) :
    Replay (parser (IndexedRoute.route f pcs)) db claim.wrong ∧
    Chain t db claim.seq claim.digest (past ++ claim.log) := by
  cases sent with
  | intro b mixLog used log c h w last out s j m u a r value v x streams msg mid rnd polys endMsg yes =>
    simp only [Boundary.claim,List.append_subset,List.cons_subset] at members
    have front : mixLog ++ (u,h)::(used ++ log) ⊆ db := by
      simp only [List.append_subset,List.cons_subset]
      exact members.1
    obtain ⟨bad,ch⟩ := TerminalGrammar.replay b.lo b.hi b.pos b.model (pcs := pcs)
      sub ok seen dec b.agree front streams msg mid rnd polys (w := w) endMsg members.2.1 yes
    refine ⟨bad.implies (transfer b.width _ _ _),?_⟩
    simpa only [Boundary.claim,List.append_assoc] using ch

def decode (e : Dispute) (prev : Digest) (log : History) :=
  (TerminalGrammar.decode e.low (e.low+e.high) e.positions (e.low+e.high+e.pos) prev log).map Prod.snd

theorem captured (sent : Sent e prev claim) (tail : History) :
    ∃ b : Boundary e,
      decode e prev (claim.log ++ tail) =
        some (b.z,b.zs,claim.reported,claim.digest,claim.seq,tail) ∧
      claim = b.claim claim.log claim.reported claim.digest claim.seq := by
  cases sent with
  | intro b mixLog used log c h w last out s j m u a r value v x streams msg mid rnd polys endMsg yes =>
    refine ⟨b,?_,rfl⟩
    have rows : (b.lo++b.hi).length = e.low+e.high := by simp [low,high]
    have width : b.zs.length = e.low+e.high+e.pos := by simp [Boundary.zs,low,high,positions,Nat.add_assoc]
    have hit := TerminalGrammar.boundary (w := w) streams msg rnd polys endMsg tail
    unfold decode
    rw [← width,← rows,← low b]
    simp only [Boundary.claim]
    rw [hit]
    rfl

theorem unique {rest tail : History} (left : Sent e prev claim) (right : Sent e prev other)
    (same : claim.log ++ rest = other.log ++ tail) : claim = other ∧ rest = tail := by
  obtain ⟨b,hb,eq⟩ := captured left rest
  obtain ⟨c,hc,eq'⟩ := captured right tail
  rw [same,hc] at hb
  simp only [Option.some.injEq,Prod.mk.injEq] at hb
  obtain ⟨z,zs,reported,digest,seq,rfl⟩ := hb
  have logs := List.append_cancel_right same
  have fixed := boundaryEq zs z
  rw [← fixed,logs,← reported,← digest,← seq] at eq
  exact ⟨eq.trans eq'.symm,rfl⟩

open Classical in
def parse (e : Dispute) (prev : Digest) (log : History) : Option (Claim × History) :=
  if ready : ∃ v : Claim × History, Sent e prev v.1 ∧ log = v.1.log ++ v.2
  then some ready.choose else none

theorem parsed {log rest : History} :
    parse e prev log = some (claim,rest) ↔ Sent e prev claim ∧ log = claim.log ++ rest := by
  constructor
  · intro eq
    unfold parse at eq
    split at eq
    · rename_i h
      have valid := h.choose_spec
      rw [Option.some.inj eq] at valid
      exact valid
    · contradiction
  · rintro ⟨sent,rfl⟩
    have ready : ∃ v : Claim × History,
        Sent e prev v.1 ∧ claim.log ++ rest = v.1.log ++ v.2 :=
      ⟨(claim,rest),sent,rfl⟩
    have same := unique sent ready.choose_spec.1 ready.choose_spec.2
    rw [parse,dite_eq_left ready]
    exact congrArg some (Prod.ext same.1.symm same.2.symm)

end
end Handoff
