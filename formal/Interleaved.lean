import MeasurementBit

/-! Classical measurements interleaved with quantum queries.
Keep an unnormalized conditional state for each classical branch. -/
namespace Interleaved
open MeasurementBit LoggedOracle Cslib Cslib.Quantum Cslib.Crypto.QROM Finset
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192

variable {X Y W : Type} [Fintype X] [Fintype Y] [Fintype W] [AddCommGroup Y] {q : ℕ}

abbrev Plan (X Y W : Type) (q : ℕ) := ℕ → Tape X Y q → Readout X Y W
abbrev Work (X Y W : Type) [Fintype X] [Fintype Y] [Fintype W] (q : ℕ) :=
  ℕ → Tape X Y q → Operation X Y W q

variable (start : X) (w0 : W) (take : Plan X Y W q) (g : Work X Y W q) (h : X → Y)

def measured (i : Fin q) (b : Tags q) := i.val == 0 || b i

open Classical in
def query (i : Fin q) (t : Tape X Y q) (b : Tags q)
    (previous : Tape X Y q → Tags q → ValueState X Y W) :=
  if measured i b then
    if h (t i).1 = (t i).2 then
      project start (t i).1 (previous (Function.update t i (start,0)) b)
    else 0
  else valueOracle addStep h (previous t b)

/-- A decision may read a bit of the private state in any basis
prepared by the preceding work gate. Save each outcome separately. -/
def answer (i : Fin q) (t : Tape X Y q)
    (previous : Tape X Y q → Tags q → ValueState X Y W) (b : Tags q) :=
  g i t b (query start h i t b previous)

open Classical in
def state : ℕ → Tape X Y q → Tags q → ValueState X Y W
  | 0,t,b =>
    if t = (fun _ => (start,0)) ∧ b = emptyTags q then
      EuclideanSpace.single (start,0,w0) 1 else 0
  | n+1,t,b =>
    if p : n < q then
      WithLp.toLp 2 fun (x,y,w) =>
        let prev := MeasurementBit.flip (n+1) (take (n+1) t x y w) b
        (answer start g h ⟨n,p⟩ t (state n) prev).ofLp (x,y,w)
    else 0

def log (t : Tape X Y q) (b : Tags q) :=
  (List.finRange q).filterMap fun (i : Fin q) => if measured i b then some (t i) else none

def gates (n : ℕ) (t : Tape X Y q) := switch (n+1) (take (n+1) t) (g n t)

local notation "S" => state start w0 take g h
local notation "G" => gates take g
local notation "P" => program save start (w0,emptyTags q) G
local notation "B" => before save start (w0,emptyTags q) G h
local notation "D" => after save start (w0,emptyTags q) G h

private theorem update (i : Fin q) (t : Tape X Y q)
    (ih : ∀ t b, part (B i t) b = S i t b) (b : Tags q) :
    part (D i t) b = query start h i t b (S i) := by
  unfold query measured
  split
  · rename_i yes
    rw [classicalCall _ _ _ _ _ _ _ yes,ih]
  · rename_i no
    rw [coherent _ _ _ _ _ _ _ (Bool.eq_false_iff.mpr no),ih]

theorem section_eq (n : ℕ) (bound : n ≤ q) (t : Tape X Y q) (b : Tags q) :
    part (B n t) b = S n t b := by
  induction n generalizing t b with
  | zero =>
    rw [LoggedOracle.empty,state]
    ext ⟨x,y,w⟩
    by_cases bt : b = emptyTags q <;> by_cases tt : t = fun _ => (start,0) <;>
      simp [part,EuclideanSpace.single,bt,tt]
    split <;> split <;> simp_all
  | succ n ih =>
    rw [advance,state,dite_eq_left (show n < q from bound)]
    ext ⟨x,y,w⟩
    rw [show G n t = switch (n+1) (take (n+1) t) (g n t) from rfl,switched]
    let p := MeasurementBit.flip (n+1) (take (n+1) t x y w) b
    exact congrArg (fun v => (g n t p v).ofLp (x,y,w))
      (update start w0 take g h ⟨n,bound⟩ t (ih (by omega)) p)

private theorem prior (i : Fin q) (t : Tape X Y q) (b : Tags q)
    (live : answer start g h i t (S i) b ≠ 0) :
    ∃ u, S i u b ≠ 0 ∧ (∀ j : Fin q, j.val < i.val → u j = t j) ∧
      (measured i b = true → h (t i).1 = (t i).2) := by
  unfold answer query at live
  split at live
  · split at live
    · rename_i yes eq
      refine ⟨Function.update t i (start,0),?_,?_,fun _ => eq⟩
      · intro z
        have pz : project start (t i).1 (S i (Function.update t i (start,0)) b) = 0 := by
          rw [z]
          ext ⟨x,y,w⟩
          simp [project]
        exact live (by rw [pz,map_zero])
      · intro j lt
        exact Function.update_of_ne (show j ≠ i by
          intro e; exact (ne_of_lt lt) (congrArg Fin.val e)) _ _
    · exact (live (map_zero _)).elim
  · rename_i no
    refine ⟨t,?_,fun _ _ => rfl,fun hit => (no hit).elim⟩
    exact fun z => live (by rw [z,map_zero,map_zero])

private theorem support (n : ℕ) (bound : n ≤ q) (t : Tape X Y q) (b : Tags q)
    (live : S n t b ≠ 0) :
    (∀ i : Fin q, n < i.val → b i = false) ∧
    (∀ j : Fin q, j.val < n → measured j b = true → h (t j).1 = (t j).2) := by
  induction n generalizing t b with
  | zero =>
    rw [state] at live
    split at live
    · rename_i on
      exact ⟨by rw [on.2]; exact fun _ _ => rfl,fun j past => by omega⟩
    · contradiction
  | succ n ih =>
    let i : Fin q := ⟨n,bound⟩
    have act : ∃ v, answer start g h i t (S n) (MeasurementBit.flip (n+1) v b) ≠ 0 := by
      by_contra! none
      apply live
      rw [state,dite_eq_left (show n < q from bound)]
      ext ⟨x,y,w⟩
      have done := congrArg (fun z : ValueState X Y W => z.ofLp (x,y,w))
        (none (take (n+1) t x y w))
      exact done
    obtain ⟨v,on⟩ := act
    obtain ⟨u,prev,old,ans⟩ := prior start w0 take g h i t _ on
    obtain ⟨free,tried⟩ := ih (by omega) u _ prev
    constructor
    · intro j fut
      simpa only [MeasurementBit.flip,ite_eq_right (ne_of_gt fut)] using free j (by omega)
    · intro j past yes
      have m : measured j (MeasurementBit.flip (n+1) v b) = true := by
        simpa only [measured,MeasurementBit.flip,ite_eq_right (ne_of_lt past)] using yes
      by_cases last : j = i
      · subst j
        exact ans m
      have lt : j.val < n := by
        have ne : j.val ≠ n := fun e => last (Fin.ext e)
        omega
      rw [← old j lt]
      exact tried j lt m

theorem genuine (n : ℕ) (bound : n ≤ q) (t : Tape X Y q) (b : Tags q) (live : S n t b ≠ 0)
    (j : Fin q) (past : j.val < n) (mark : measured j b = true) :
    h (t j).1 = (t j).2 := (support start w0 take g h n bound t b live).2 j past mark

open Classical in
/-- The state for a given history is the usual unnormalized projection of
the previous answer onto exactly the chosen outcome. -/
theorem projection (i j : Fin q) (next : j.val = i.val+1)
    (t : Tape X Y q) (b : Tags q) (x : X) (y : Y) (w : W) :
    (S (i.val+1) t b).ofLp (x,y,w) =
      if take (i.val+1) t x y w = b j then
        (answer start g h i t (S i) (Function.update b j false)).ofLp (x,y,w)
      else 0 := by
  let v := take (i.val+1) t x y w
  let r := MeasurementBit.flip (i.val+1) v b
  rw [state,dite_eq_left i.isLt]
  change (answer start g h i t (S i) r).ofLp (x,y,w) = _
  split
  · rename_i bit
    have same : r = Function.update b j false := by
      funext a
      by_cases eq : a = j
      · subst a
        simp [r,MeasurementBit.flip,next,v,bit]
      have ne : a.val ≠ i.val+1 := fun e => eq (Fin.ext (e.trans next.symm))
      simp [r,MeasurementBit.flip,ne,eq]
    rw [same]
  · rename_i diff
    have z : answer start g h i t (S i) r = 0 := by
      by_contra active
      obtain ⟨u,prev,_⟩ := prior start w0 take g h i t r active
      have off := (support start w0 take g h i i.isLt.le u r prev).1 j (by omega)
      have dis : v ≠ b j := diff
      unfold r MeasurementBit.flip at off
      rw [ite_eq_left next] at off
      cases v0 : v <;> cases b0 : b j <;> simp_all
    rw [z]
    rfl

/-- There is no measurement of a next decision after the last call. -/
theorem finish (i : Fin q) (last : q = i.val+1) (t : Tape X Y q) (b : Tags q) :
    S (i.val+1) t b = answer start g h i t (S i) b := by
  rw [state,dite_eq_left i.isLt]
  ext ⟨x,y,w⟩
  let v := take (i.val+1) t x y w
  have e : MeasurementBit.flip (i.val+1) v b = b := by
    funext j
    simp [MeasurementBit.flip,show j.val ≠ i.val + 1 by omega]
  change (answer start g h i t (S i) (MeasurementBit.flip (i.val+1) v b)).ofLp (x,y,w) = _
  rw [e]

theorem included (pos : 0 < q) (t : Tape X Y q) (b : Tags q) (live : S q t b ≠ 0)
    (x : X) (y : Y) (w : W) :
    log t b ⊆ List.ofFn fun i => saved pos i (x,y,(w,b),t) := by
  intro pair mem
  obtain ⟨j,_,hj⟩ := List.mem_filterMap.mp mem
  split at hj
  · rename_i mark
    cases hj
    refine List.mem_ofFn.mpr ⟨j,?_⟩
    unfold saved
    dsimp only
    split
    · rename_i eq
      have u := genuine start w0 take g h _ le_rfl t b live j j.isLt mark
      have v := genuine start w0 take g h _ le_rfl t b live ⟨0,pos⟩ pos rfl
      exact Prod.ext eq.symm (v.symm.trans ((congrArg h eq.symm).trans u))
    · rfl
  · contradiction

private def registerOrder :
    ((Tape X Y q × Tags q) × X × Y × W) ≃ Basis X Y (W × Tags q) q :=
  { toFun := fun ((t,b),x,y,w) => (x,y,(w,b),t)
    invFun := fun (x,y,(w,b),t) => ((t,b),x,y,w)
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }

private theorem energy (a : Tape X Y q × Tags q) : ‖S q a.1 a.2‖^2 =
    ∑ p : X × Y × W, ‖((P).runAt addStep h q).ofLp (registerOrder (a,p))‖^2 := by
  rw [← section_eq _ _ _ _ _ _ le_rfl, EuclideanSpace.norm_sq_eq]
  refine sum_congr rfl ?_
  rintro ⟨x,y,w⟩ _
  have e := finalSection save start (w0,emptyTags q) G h a.1 x y (w,a.2)
  exact congrArg (fun z : ℂ => ‖z‖^2) e.symm

open Classical in
def probability (event : List (X × Y) → Prop) : ℝ :=
  ∑ a : Tape X Y q × Tags q, if event (log a.1 a.2) then ‖S q a.1 a.2‖^2 else 0

theorem normalized : ∑ a : Tape X Y q × Tags q, ‖S q a.1 a.2‖^2 = 1 := by
  simp_rw [energy]
  have mass : ‖(P).runAt addStep h q‖ = 1 := by
    unfold QuantumOracleAlg.runAt
    rw [norm_runValue,LoggedOracle.normalized]
  have eq := EuclideanSpace.norm_sq_eq ((P).runAt addStep h q)
  rw [← registerOrder.sum_comp,Fintype.sum_prod_type,mass,one_pow] at eq
  exact eq.symm

open Classical in
theorem transfer (pos : 0 < q) (event loss : List (X × Y) → Prop)
    (imp : ∀ a b, a ⊆ b → event a → loss b) :
    probability start w0 take g h event ≤
      measureProb ((P).runAt addStep h q)
        (univ.filter fun z => loss (List.ofFn fun i => saved pos i z)) := by
  unfold probability measureProb
  conv_rhs => rw [sum_filter,← registerOrder.sum_comp,Fintype.sum_prod_type]
  refine sum_le_sum ?_
  intro a _
  by_cases hit : event (log a.1 a.2)
  · rw [ite_eq_left hit]
    by_cases zero : S q a.1 a.2 = 0
    · rw [zero,norm_zero,zero_pow (by decide : 2 ≠ 0)]
      exact sum_nonneg fun _ _ => by split <;> first | exact sq_nonneg _ | exact le_rfl
    rw [energy]
    refine sum_le_sum ?_
    rintro ⟨x,y,w⟩ _
    split
    · exact le_rfl
    · rename_i bad
      exact (bad (imp _ _ (included start w0 take g h pos a.1 a.2 zero x y w) hit)).elim
  · rw [ite_eq_right hit]
    exact sum_nonneg fun _ _ => by split <;> first | exact sq_nonneg _ | exact le_rfl

end
end Interleaved
