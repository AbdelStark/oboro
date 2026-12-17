import CausalEvaluation

/-! A single event for a raw digest collision, a contradictory
opening, a change between passes, or an erroneous public evaluation. -/
namespace AuthenticatedGraph
open HashDependencies OracleAddress
open JointInputs (History Read Attached)
open ExpansionMasks (exposed scheme)
open M31Tower (F E16)
open RowBindings (Index)
open LoggedOracle (Gate Inputs selected firstSlot saved)
open Cslib Cslib.Crypto.QROM Cslib.Quantum
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 850000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {db tape : History} {t : Address → Digest}

def Alias (l : History) := ∃ x y v, (x,v) ∈ l ∧ (y,v) ∈ l ∧ x ≠ y

def Conflict (db : History) :=
  ∃ (P : Type) (r : Read P) (u v : P),
    QueryFrames.RawRead db r u ∧ QueryFrames.RawRead db r v ∧ u ≠ v

def Changed (db : History) :=
  ∃ past : History, past ⊆ db ∧ ∃ requests xs ys,
    List.Forall₂ (Attached past) requests xs ∧
    List.Forall₂ (Attached db) requests ys ∧ xs ≠ ys

def Replaced (db : History) :=
  ∃ (src n r : ℕ) (root : Digest) (all sub : ℕ → Fin r → F) (qs : List ℕ) (i : Index n),
    BaseColumns.Bundle db src n root all (List.range (2^n)) ∧
    BaseColumns.Bundle db src n root sub qs ∧ i.val ∈ qs ∧ sub i.val ≠ all i.val

def Broken (db : History) := Conflict db ∨ Changed db ∨ Replaced db

theorem consistent (fn : Functional db) (safe : ¬ (scheme codec t).Collides db) :
    ¬ Broken db := by
  rintro (⟨_,_,_,_,a,b,bad⟩|⟨_,sub,_,_,_,a,b,bad⟩|⟨_,_,_,_,_,_,_,i,a,b,mem,bad⟩)
  · exact bad (Runs.unique _ fn safe (a _) (b _))
  · exact bad (JointInputs.immutable fn safe sub a b)
  · exact bad (BaseColumns.binding fn safe a b i mem)

/-- A successor path failure is already a conflict of raw reads. -/
theorem successor {src n r : ℕ} {root : Digest} {xs ys : List ℕ}
    {a b : ℕ → ColumnCells.Column r}
    (left : ColumnCells.Bundle OracleAddress.wire src db n root a xs)
    (right : ColumnCells.Bundle OracleAddress.wire src db n root b ys)
    (i : Index n) (ha : i.val ∈ xs) (hb : i.val ∈ ys)
    (bad : a i.val ≠ b i.val) : Broken db :=
  .inl ⟨_,ColumnCells.reader OracleAddress.wire src r n root i,a i.val,b i.val,
    fun s => ColumnCells.individual s left i ha,
    fun s => ColumnCells.individual s right i hb,bad⟩

section
variable {W : Type} [Fintype W]

open Classical in
private theorem view {n : ℕ} (take : Fin n → W → Bool) (start : Address)
    (work : W) (gs : ℕ → Gate Address Digest W n)
    (pos : 0 < n) (first : ∀ w, take ⟨0,pos⟩ w = true) (h : Address → Digest)
    (a : LoggedOracle.Basis Address Digest W n)
    (hit : ((LoggedOracle.program take start work gs).runAt addStep
        (Expose.patch (exposed codec) t h) n).ofLp a ≠ 0) :
    QueryFrames.Matches (List.ofFn fun i => saved pos i a) t ∧
    ∀ j, Functional (List.ofFn fun i => Expose.trimmed (exposed codec) (saved pos) j i a) := by
  let f := Expose.patch (exposed codec) t h
  have inv : ∀ i, f (saved pos i a).1 = (saved pos i a).2 :=
    fun i => (LoggedOracle.recorded take start work gs pos first f a hit i).1
  constructor
  · intro x v mem key
    obtain ⟨i,hi⟩ := List.mem_ofFn.mp mem
    change saved pos i a = (x,v) at hi
    have eq := inv i
    rw [hi] at eq
    simpa only [f,Expose.patch,ite_eq_left key] using eq
  · intro j
    have entries : ∀ y ∈ List.ofFn (fun i => Expose.trimmed (exposed codec) (saved pos) j i a),
        f y.1 = y.2 := by
      intro y mem
      obtain ⟨i,rfl⟩ := List.mem_ofFn.mp mem
      simp only [Expose.trimmed]
      split
      · exact inv j
      · exact inv i
    intro x left y right same
    rw [← entries x left,← entries y right,same]

private theorem raw {n : ℕ} (l : Fin n → Address × Digest) :
    Alias (List.ofFn l) → ∃ i j, (l i).1 ≠ (l j).1 ∧ (l i).2 = (l j).2 := by
  rintro ⟨x,y,v,a,b,ne⟩
  obtain ⟨i,hi⟩ := List.mem_ofFn.mp a
  obtain ⟨j,hj⟩ := List.mem_ofFn.mp b
  exact ⟨i,j,by simpa only [hi,hj] using ne,by rw [hi,hj]⟩

end

variable {W : Type} [Fintype W]

def win (src : IndexedParser.SourceId) (f : DecodedProjection.DecodeTile) (a : Inputs W) :=
  Alias (List.ofFn fun i => saved firstSlot.isLt i a) ∨
    Broken (retained (saved firstSlot.isLt) firstSlot a) ∨ CausalEvaluation.win src f a

open Classical in
/-- The probability includes authentication errors. The adversary does not
have to name a bad input, layer, opening or request before the experiment. -/
theorem bound (src : IndexedParser.SourceId) (f : DecodedProjection.DecodeTile)
    (keep : Fin Calls → W → Bool) (work : W) (gates : ℕ → Gate Address Digest W Calls) :
    (𝔼 h : Address → Digest,
      Expose.chance (LoggedOracle.program (selected keep) initial work gates)
        (win src f) h) < 1 / 2^179 := by
  refine LoggedOracle.conditional keep work gates (win src f) src f ?_
  intro t _ h a hit won notRaw safe
  obtain ⟨matchTable,fn⟩ :=
    view (selected keep) initial work gates firstSlot.isLt (fun _ => rfl) h a hit
  rcases won with collision | broken | bad
  · exact (notRaw (raw _ collision)).elim
  · exact (consistent (fn firstSlot) safe broken).elim
  · exact QueryFrames.trace matchTable (CausalEvaluation.witness bad)

end
end AuthenticatedGraph
