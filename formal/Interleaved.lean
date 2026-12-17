import MeasurementBit

/-! Classical measurements interleaved with quantum queries.
Keep an unnormalized conditional state for each classical branch. -/
namespace Interleaved
open MeasurementBit LoggedOracle Cslib Cslib.Quantum Cslib.Crypto.QROM Finset
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192

variable {X Y W : Type} [Fintype X] [Fintype Y] [Fintype W] [AddCommGroup Y] {q : ℕ}

abbrev Plan (X Y : Type) (q : ℕ) := ℕ → Tape X Y q → Bool

variable (start : X) (w0 : W) (take : Plan X Y q) (g : ℕ → Gate X Y W q) (h : X → Y)

/-- Only strictly earlier recorded answers can determine whether the
current address will be measured. Slot zero initializes the log. -/
def measured (n : ℕ) (t : Tape X Y q) :=
  n == 0 || take n (fun j => if j.val < n then t j else (start,0))

omit [Fintype X] [Fintype Y] in
theorem unchanged (n : ℕ) (i : Fin q) (t : Tape X Y q) (v : X × Y) (le : n ≤ i.val) :
    measured start take n (Function.update t i v) = measured start take n t := by
  unfold measured
  congr! 2
  funext j
  by_cases lt : j.val < n
  · have ne : j ≠ i := by rintro rfl; omega
    rw [Function.update_of_ne ne]
  · simp [lt]

open Classical in
def query (i : Fin q) (t : Tape X Y q) (previous : Tape X Y q → ValueState X Y W) :=
  if measured start take i t then
    if h (t i).1 = (t i).2 then
      project start (t i).1 (previous (Function.update t i (start,0)))
    else 0
  else valueOracle addStep h (previous t)

open Classical in
/-- Each classical query measures just the address. The work state
survives between calls, including across sessions. -/
def state : ℕ → Tape X Y q → ValueState X Y W
  | 0,t =>
    if t = (fun _ => (start,0)) then EuclideanSpace.single (start,0,w0) 1 else 0
  | n+1,t =>
    if p : n < q then g n t (query start take h ⟨n,p⟩ t (state n)) else 0

def log (t : Tape X Y q) :=
  (List.finRange q).filterMap fun (i : Fin q) => if measured start take i t then some (t i) else none

def gates (n : ℕ) (t : Tape X Y q) :=
  switch (measured start take n t) (measured start take (n+1) t) (g n t)

local notation "S" => state start w0 take g h
local notation "G" => gates start take g
local notation "P" => program save start (w0,true) G
local notation "B" => before save start (w0,true) G h
local notation "D" => after save start (w0,true) G h

private theorem update (i : Fin q) (t : Tape X Y q)
    (ih : ∀ t b, part (B i t) b = if b = measured start take i t then S i t else 0)
    (b : Bool) :
    part (D i t) b =
      if b = measured start take i t then query start take h i t (S i) else 0 := by
  have adj := unchanged start take i i t (start,0) le_rfl
  by_cases tag : b = measured start take i t
  · rw [ite_eq_left tag,query]
    split
    · rename_i yes
      have m : (i.val == 0 || b) = true := by simp [tag,yes]
      rw [classicalCall _ _ _ _ _ _ _ m,ih,adj,ite_eq_left tag]
    · rename_i no
      have nz : i.val ≠ 0 := by intro z; simp [measured,z] at no
      have m : (i.val == 0 || b) = false := by simp [tag,nz,no]
      rw [coherent _ _ _ _ _ _ _ m,ih,ite_eq_left tag]
  · rw [ite_eq_right tag]
    apply MeasurementBit.zero
    · rw [ih,ite_eq_right tag]
    · rw [ih,adj,ite_eq_right tag]

theorem section_eq (n : ℕ) (bound : n ≤ q) (t : Tape X Y q) (b : Bool) :
    part (B n t) b = if b = measured start take n t then S n t else 0 := by
  induction n generalizing t b with
  | zero =>
    rw [LoggedOracle.empty,state]
    ext ⟨x,y,w⟩
    cases b <;> by_cases eq : t = fun _ => (start,0) <;>
      simp [measured,eq,part,EuclideanSpace.single,Prod.mk.injEq]
    split <;> split <;> simp_all [Prod.mk.injEq]
  | succ n ih =>
    rw [advance,state,dite_eq_left (show n < q from bound)]
    exact tagged _ _ _ _ _ (update start w0 take g h ⟨n,bound⟩ t
      (ih (by omega))) b

theorem genuine (n : ℕ) (bound : n ≤ q) (t : Tape X Y q) (live : S n t ≠ 0)
    (j : Fin q) (past : j.val < n) (mark : measured start take j t = true) :
    h (t j).1 = (t j).2 := by
  induction n generalizing t with
  | zero => omega
  | succ n ih =>
    let i : Fin q := ⟨n,bound⟩
    rw [state,dite_eq_left (show n < q from bound)] at live
    unfold query at live
    split at live
    · split at live
      · rename_i yes eq
        by_cases same : j = i
        · subst j
          exact eq
        have prior : S n (Function.update t i (start,0)) ≠ 0 := by
          intro z
          have pz : project start (t i).1 (S n (Function.update t i (start,0))) = 0 := by
            rw [z]
            ext ⟨x,y,w⟩
            simp [project]
          exact live (by rw [pz,map_zero])
        have lt : j.val < n := by
          have ne : j.val ≠ n := fun e => same (Fin.ext e)
          omega
        have m : measured start take j (Function.update t i (start,0)) = true := by
          rw [unchanged _ _ _ _ _ _ lt.le,mark]
        simpa only [Function.update_of_ne same] using ih (by omega) _ prior lt m
      · exact (live (map_zero _)).elim
    · rename_i quantum
      have prior : S n t ≠ 0 := by intro z; exact live (by rw [z,map_zero,map_zero])
      have ne : j.val ≠ n := by
        intro e
        have same : j = i := Fin.ext e
        subst j
        exact quantum mark
      exact ih (by omega) _ prior (by omega) mark

theorem included (pos : 0 < q) (t : Tape X Y q) (live : S q t ≠ 0)
    (x : X) (y : Y) (w : W × Bool) :
    log start take t ⊆ List.ofFn fun i => saved pos i (x,y,w,t) := by
  intro b mem
  obtain ⟨j,_,hj⟩ := List.mem_filterMap.mp mem
  split at hj
  · rename_i mark
    cases hj
    refine List.mem_ofFn.mpr ⟨j,?_⟩
    unfold saved
    dsimp only
    split
    · rename_i eq
      have u := genuine start w0 take g h _ le_rfl t live j j.isLt mark
      have v := genuine start w0 take g h _ le_rfl t live ⟨0,pos⟩ pos rfl
      exact Prod.ext eq.symm (v.symm.trans ((congrArg h eq.symm).trans u))
    · rfl
  · contradiction

private def registerOrder :
    (Tape X Y q × X × Y × W) ≃ Basis X Y W q :=
  { toFun := fun (t,x,y,w) => (x,y,w,t)
    invFun := fun (x,y,w,t) => (t,x,y,w)
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }

private theorem energy (t : Tape X Y q) : ‖S q t‖^2 =
    ∑ a : X × Y × W × Bool, ‖((P).runAt addStep h q).ofLp (a.1,a.2.1,a.2.2,t)‖^2 := by
  have slice : ‖B q t‖^2 = ‖S q t‖^2 := by
    rw [MeasurementBit.norm_sq]
    simp [section_eq start w0 take g h _ le_rfl]
    cases measured start take q t <;> simp
  rw [← slice,EuclideanSpace.norm_sq_eq]
  refine sum_congr rfl ?_
  rintro ⟨x,y,w⟩ _
  rw [finalSection]

open Classical in
/-- Each state's squared norm already includes all previous measurement
probabilities. The sum integrates out the final work registers. -/
def probability (event : List (X × Y) → Prop) : ℝ :=
  ∑ t : Tape X Y q, if event (log start take t) then ‖S q t‖^2 else 0

theorem normalized : ∑ t : Tape X Y q, ‖S q t‖^2 = 1 := by
  simp_rw [energy]
  have mass : ‖(P).runAt addStep h q‖ = 1 := by
    unfold QuantumOracleAlg.runAt
    rw [norm_runValue,LoggedOracle.normalized]
  have eq := EuclideanSpace.norm_sq_eq ((P).runAt addStep h q)
  rw [← (registerOrder (W := W × Bool)).sum_comp,Fintype.sum_prod_type,mass,one_pow] at eq
  exact eq.symm

open Classical in
theorem transfer (pos : 0 < q) (event loss : List (X × Y) → Prop)
    (imp : ∀ a b, a ⊆ b → event a → loss b) :
    probability start w0 take g h event ≤
      measureProb ((P).runAt addStep h q)
        (univ.filter fun z => loss (List.ofFn fun i => saved pos i z)) := by
  unfold probability measureProb
  rw [sum_filter,← (registerOrder (W := W × Bool)).sum_comp,Fintype.sum_prod_type]
  refine sum_le_sum ?_
  intro t _
  by_cases hit : event (log start take t)
  · rw [ite_eq_left hit]
    by_cases zero : S q t = 0
    · rw [zero,norm_zero,zero_pow (by decide : 2 ≠ 0)]
      exact sum_nonneg fun _ _ => by split <;> first | exact sq_nonneg _ | exact le_rfl
    rw [energy]
    refine sum_le_sum ?_
    rintro ⟨x,y,w⟩ _
    split
    · exact le_rfl
    · rename_i bad
      exact (bad (imp _ _ (included start w0 take g h pos t zero x y w) hit)).elim
  · rw [ite_eq_right hit]
    exact sum_nonneg fun _ _ => by split <;> first | exact sq_nonneg _ | exact le_rfl


end
end Interleaved
