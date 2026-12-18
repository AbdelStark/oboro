import LoggedOracle

/-! Run an ordinary quantum algorithm, measure all its output registers, then
make classical queries. Embed each such history in a recorded execution. -/
namespace ClassicalQueries
open Cslib Cslib.Quantum Cslib.Crypto.QROM LoggedOracle
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192

variable {X Y W : Type} [Fintype X] [Fintype Y] [Fintype W] [AddCommGroup Y] {q : ℕ}

abbrev Output (X Y W : Type) := X × Y × W
abbrev Next (X Y W : Type) := Output X Y W → List (X × Y) → X

/-- Most recent first. Each decision sees just the measured registers
and the replies to its own earlier queries. -/
def history (ask : Next X Y W) (h : X → Y) (a : Output X Y W) : ℕ → List (X × Y)
  | 0 => []
  | n+1 =>
    let t := history ask h a n
    let x := ask a t
    (x,h x)::t

/-- Prepare even a non-basis initial state without any oracle query. -/
private theorem prepare {I : Type} [Fintype I] [DecidableEq I] (v : EuclideanSpace ℂ I) (unit : ‖v‖ = 1)
    (b : I) : ∃ U : EuclideanSpace ℂ I →ₗᵢ[ℂ] EuclideanSpace ℂ I,
      U (EuclideanSpace.single b 1) = v := by
  let e : EuclideanSpace ℂ I := EuclideanSpace.single b 1
  let S := Submodule.span ℂ {e}
  let l : S →ₗᵢ[ℂ] EuclideanSpace ℂ I := {
    toFun x := x.val.ofLp b • v
    map_add' := by intro x y; simp [add_smul]
    map_smul' := by intro c x; simp [mul_smul]
    norm_map' := by
      intro x
      obtain ⟨c,hc⟩ := Submodule.mem_span_singleton.mp x.property
      change ‖x.val.ofLp b • v‖ = ‖x.val‖
      rw [← hc]
      simp [e,EuclideanSpace.single,norm_smul,unit] }
  have m : e ∈ S := Submodule.mem_span_singleton_self e
  refine ⟨l.extend,(l.extend_apply ⟨e,m⟩).trans ?_⟩
  change e.ofLp b • v = v
  simp [e,EuclideanSpace.single]

open Classical in
private def exchange (start : X) (dest : Y → W → X) : Output X Y W → Output X Y W
  | (x,y,w) => (Equiv.swap start (dest y w) x,y,w)

omit [Fintype X] [Fintype Y] [Fintype W] [AddCommGroup Y] in
private theorem involution (start : X) (dest : Y → W → X) :
    Function.Involutive (exchange start dest) := by
  rintro ⟨x,y,w⟩
  simp [exchange]

private def route (start : X) (dest : Y → W → X) :
    ValueState X Y W →ₗᵢ[ℂ] ValueState X Y W :=
  (LinearIsometryEquiv.piLpCongrLeft 2 ℂ ℂ
    ⟨exchange start dest,exchange start dest,involution _ _,involution _ _⟩).toLinearIsometry

omit [AddCommGroup Y] in
private theorem routed (start : X) (dest : Y → W → X) (ψ : ValueState X Y W) (y : Y) (w : W) :
    (route start dest ψ).ofLp (dest y w,y,w) = ψ.ofLp (start,y,w) := by
  change ψ.ofLp (exchange start dest (dest y w,y,w)) = _
  simp [exchange]

variable (start : X) (w0 : W) (A : QuantumOracleAlg X Y W)
  (unit : ‖A.init‖ = 1) (fits : A.queries+2 ≤ q) (ask : Next X Y W)

def keep (j : Fin q) (_ : W) := j.val == 0 || decide (A.queries < j.val)

def outSlot : Fin q := ⟨A.queries+1,by omega⟩

private def read (t : Tape X Y q) : ℕ → List (X × Y)
  | 0 => []
  | n+1 =>
    if p : A.queries+2+n < q then t ⟨_,p⟩ :: read t n else []

private def dest (j : ℕ) (t : Tape X Y q) (y : Y) (w : W) : X :=
  if j+1 < q then ask ((t (outSlot A fits)).1,y,w) (read A t (j-(A.queries+1)))
  else start

open Classical in
def gates (j : ℕ) (t : Tape X Y q) : ValueState X Y W →ₗᵢ[ℂ] ValueState X Y W :=
  if j = 0 then (A.unitary 0).comp (prepare A.init unit (start,0,w0)).choose
  else if j ≤ A.queries then A.unitary j
  else route start (dest start A fits ask j t)

def seed (h : X → Y) : Tape X Y q :=
  Function.update (fun _ => (start,0)) ⟨0,by omega⟩ (start,h start)

local notation "G" => gates start w0 A unit fits ask
local notation "B" => before (keep A) start w0 G
local notation "D" => after (keep A) start w0 G

theorem quantum (h : X → Y) (n : ℕ) (p : n ≤ A.queries) :
    B h (n+1) (seed start A fits h) = A.runAt addStep h n := by
  induction n with
  | zero =>
    rw [advance]
    have yes : ∀ w, keep A (q := q) ⟨0,by omega⟩ w = true := fun _ => rfl
    rw [seed,beginning _ _ _ _ _ _ yes]
    classical
    exact congrArg (fun v => A.unitary 0 v) (prepare A.init unit (start,0,w0)).choose_spec
  | succ n ih =>
    let j : Fin q := ⟨n+1,by omega⟩
    have no : ∀ w, keep A j w = false := by simp [keep,j,not_lt.mpr p]
    rw [advance,unmarked _ _ _ _ _ j _ no]
    rw [ih (by omega)]
    simp only [gates,Nat.succ_ne_zero,↓reduceIte,p]
    rfl

variable (h : X → Y) (a : Output X Y W)

/-- The two extra queries use the fixed initial address and the measured
address register. Keeping the latter avoids assuming a clean register. -/
def record : ℕ → Tape X Y q
  | 0 => Function.update (seed start A fits h) (outSlot A fits) (a.1,h a.1)
  | n+1 =>
    let t := record n
    let x := ask a (history ask h a n)
    if p : A.queries+2+n < q then Function.update t ⟨_,p⟩ (x,h x) else t

local notation "T" => record start A fits ask h a

theorem early (n : ℕ) (j : Fin q) (e : j.val < A.queries+2) :
    T n j = T 0 j := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [record.eq_2]
    dsimp only
    split
    · rename_i p
      have ne : j ≠ ⟨A.queries+2+n,p⟩ := by intro eq; rw [eq] at e; simp at e
      rw [Function.update_of_ne ne,ih]
    · exact ih

theorem output (n : ℕ) : T n (outSlot A fits) = (a.1,h a.1) := by
  rw [early _ _ _ _ _ _ _ _ (by simp [outSlot]),record,Function.update_self]

theorem unused (n : ℕ) (j : Fin q) (e : A.queries+2+n ≤ j.val) :
    T n j = (start,0) := by
  induction n with
  | zero =>
    have ne : j ≠ outSlot A fits := by intro eq; rw [eq] at e; simp [outSlot] at e
    have nz : j ≠ ⟨0,by omega⟩ := by intro eq; rw [eq] at e; simp at e
    rw [record,Function.update_of_ne ne,seed,Function.update_of_ne nz]
  | succ n ih =>
    rw [record]
    dsimp only
    split
    · rename_i p
      have ne : j ≠ ⟨A.queries+2+n,p⟩ := by intro eq; rw [eq] at e; simp at e
      rw [Function.update_of_ne ne]
      exact ih (by omega)
    · exact ih (by omega)

omit [AddCommGroup Y] in
private theorem stable (t : Tape X Y q) (n : ℕ) (j : Fin q) (b : X × Y)
    (late : A.queries+2+n ≤ j.val) :
    read A (Function.update t j b) n = read A t n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have p : A.queries+2+n < q := by omega
    have ne : (⟨A.queries+2+n,p⟩ : Fin q) ≠ j := by
      intro eq
      rw [← eq] at late
      simp at late
    rw [read,read,dite_eq_left p,dite_eq_left p,Function.update_of_ne ne,ih (by omega)]

theorem replies (n : ℕ) (room : A.queries+2+n ≤ q) :
    read A (T n) n = history ask h a n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have p : A.queries+2+n < q := room
    simp only [record,dite_eq_left p,read,Function.update_self,history]
    rw [stable _ _ _ _ _ le_rfl,ih (by omega)]

local notation "F" => dest start A fits ask

private theorem next (n : ℕ) (room : A.queries+2+n < q) :
    F (A.queries+1+n) (T n) a.2.1 a.2.2 = ask a (history ask h a n) := by
  unfold dest
  rw [ite_eq_left (by omega),output,Nat.add_sub_cancel_left,replies _ _ _ _ _ _ _ room.le]

private theorem turn (j : Fin q) (post : A.queries < j.val)
    (t : Tape X Y q) (x : X) (blank : t j = (start,0)) (y : Y) (w : W) :
    let t' := Function.update t j (x,h x)
    (B h (j.val+1) t').ofLp (F j t' y w,y,w) =
      (B h j t).ofLp (x,y,w) := by
  have yes : keep A j w = true := by simp [keep,post]
  dsimp only
  rw [advance]
  unfold gates
  rw [ite_eq_right (by omega),ite_eq_right (not_le.mpr post),routed]
  exact marked _ _ _ _ _ _ _ _ _ _ yes blank

/-- After n verifier calls, the selected branch has exactly the amplitude
of the measured outcome of the original algorithm. -/
theorem branch (n : ℕ) (room : A.queries+2+n ≤ q) :
    (B h (A.queries+2+n) (T n)).ofLp
      (F (A.queries+1+n) (T n) a.2.1 a.2.2,a.2.1,a.2.2) =
    (A.run addStep h).ofLp a := by
  induction n with
  | zero =>
    have ne : outSlot A fits ≠ ⟨0,by omega⟩ := by
      intro eq
      simpa [outSlot] using congrArg Fin.val eq
    have blank : seed start A fits h (outSlot A fits) = (start,0) := by
      rw [seed,Function.update_of_ne ne]
    have eq := turn start w0 A unit fits ask h (outSlot A fits) (by simp [outSlot])
      _ a.1 blank a.2.1 a.2.2
    exact eq.trans (congrArg (fun v => v.ofLp a)
      (quantum start w0 A unit fits ask h A.queries le_rfl))
  | succ n ih =>
    let j : Fin q := ⟨A.queries+2+n,room⟩
    have blank := unused start A fits ask h a n j le_rfl
    have eq := turn start w0 A unit fits ask h j (by simp [j]; omega)
      _ (ask a (history ask h a n)) blank a.2.1 a.2.2
    have p : A.queries+2+n < q := room
    have prev := ih p.le
    rw [next _ _ _ _ _ _ _ p] at prev
    rw [record.eq_2]
    dsimp only
    rw [dite_eq_left p,show A.queries+1+(n+1) = j.val by dsimp [j]; omega]
    exact eq.trans prev

def embed : Basis X Y W q :=
  (start,a.2.1,a.2.2,T (q-(A.queries+2)))

theorem injective : Function.Injective (embed start A fits ask h) := by
  rintro ⟨x,y,w⟩ ⟨x',y',w'⟩ e
  have addr := congrArg (fun z => (z.2.2.2 (outSlot A fits)).1) e
  simp only [embed,output] at addr
  exact Prod.ext addr (Prod.ext (congrArg (fun z => z.2.1) e)
    (congrArg (fun z => z.2.2.1) e))

theorem amplitude :
    ((program (keep A) start w0 G).runAt addStep h q).ofLp (embed start A fits ask h a) =
      (A.run addStep h).ofLp a := by
  unfold embed
  rw [finalSection]
  have e := branch start w0 A unit fits ask h a (q-(A.queries+2)) (by omega)
  rw [Nat.add_sub_of_le fits,dest,ite_eq_right (by omega)] at e
  exact e

open Finset
open Classical in
/-- Transfer a bad event from an ordinary prover and its classical
postprocessing to a fixed event on the output of the recorded program.
Only the former event may refer directly to the oracle. -/
theorem transfer (win : Output X Y W → Prop) (loss : Basis X Y W q → Prop)
    (sub : ∀ a, win a → loss (embed start A fits ask h a)) :
    measureProb (A.run addStep h) (univ.filter win) ≤
    measureProb ((program (keep A) start w0 G).runAt addStep h q) (univ.filter loss) := by
  let f := embed start A fits ask h
  have cover : (univ.filter win).image f ⊆ univ.filter loss := by
    intro b hb
    obtain ⟨a,ha,rfl⟩ := mem_image.mp hb
    exact mem_filter.mpr ⟨mem_univ _,sub a (mem_filter.mp ha).2⟩
  apply le_trans _ (measureProb_mono _ cover)
  unfold measureProb
  rw [sum_image (injective start A fits ask h).injOn]
  exact le_of_eq (sum_congr rfl fun v _ => by rw [amplitude])


end
end ClassicalQueries
