import SessionGuarantee

/-! A complete invocation includes adapter pins and native calls, even if it rejects.
    Bind the counts to an actual partition of the tape before using the budget. -/
namespace AttemptCounts
open OracleAddress HashDependencies
open FieldStream (Block Tape)
open ChallengeReplay (log fits)
open JointInputs (History)
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

/-- Each row has a status, zero to five adapter request pins and five native counters.
The bins are SHA finalization, Q44 leaves and parents, and embedding leaves and parents. -/
structure Row where
  accepted : Bool
  pins : Nat
  bins : Fin 5 → Nat

def Row.cost (r : Row) : Nat := r.pins + ∑ i, r.bins i

def Row.ok (r : Row) : Bool := decide (r.pins ≤ 5 ∧ ∀ i, r.bins i < 2^64)

def total (setup : Nat) (rs : List Row) := setup + (rs.map Row.cost).sum

def check (setup : Nat) (rs : List Row) : Bool :=
  decide (setup ≤ 2^79 ∧ rs.length ≤ 2^20) && rs.all Row.ok

theorem single (r : Row) (ok : r.ok = true) : r.cost ≤ 5 * 2^64 := by
  obtain ⟨p,h⟩ := of_decide_eq_true ok
  have b : (∑ i, r.bins i) ≤ ∑ _ : Fin 5, (2^64-1 : ℕ) :=
    Finset.sum_le_sum fun i _ => Nat.le_sub_one_of_lt (h i)
  norm_num at b
  unfold Row.cost
  omega

theorem sum (rs : List Row) (ok : rs.all Row.ok = true) :
    (rs.map Row.cost).sum ≤ rs.length * (5 * 2^64) := by
  induction rs with
  | nil => simp
  | cons r rs ih =>
    obtain ⟨p,h⟩ := Bool.and_eq_true_iff.mp ok
    simp only [List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul]
    have b := single r p
    have d := ih h
    omega

theorem budget {setup adv : Nat} {rs : List Row} (limit : adv ≤ 2^100)
    (ok : check setup rs = true) : adv + 2 + total setup rs ≤ Calls := by
  obtain ⟨c,h⟩ := Bool.and_eq_true_iff.mp ok
  obtain ⟨a,b⟩ := of_decide_eq_true c
  have bound := Nat.le_trans (sum rs h) (Nat.mul_le_mul_right _ b)
  unfold total Calls
  omega

structure Attempt where
  accepted : Bool
  pins : Tape
  bins : Fin 5 → Tape

def Attempt.report (a : Attempt) : Row :=
  ⟨a.accepted,a.pins.length,fun i => (a.bins i).length⟩

def Attempt.entries (a : Attempt) := a.pins ++ (List.ofFn a.bins).flatten

theorem one (a : Attempt) : a.entries.length = a.report.cost := by
  rw [Attempt.entries,List.length_append,List.length_flatten,List.map_ofFn,List.sum_ofFn]
  rfl

def tape (setup : Tape) (xs : List Attempt) := setup ++ (xs.map Attempt.entries).flatten

theorem count (setup : Tape) (xs : List Attempt) :
    (tape setup xs).length = total setup.length (xs.map Attempt.report) := by
  simp only [tape,total,List.length_append,List.length_flatten,List.map_map]
  have e : List.length ∘ Attempt.entries = Row.cost ∘ Attempt.report := funext one
  rw [e]

structure Recorded (setup : Tape) (xs : List Attempt) (u : History) : Prop where
  ok : check setup.length (xs.map Attempt.report) = true
  room : fits (tape setup xs)
  covered : List.Subperm (log (tape setup xs)) u

variable {setup : Tape} {xs : List Attempt} {u : History}

theorem paid (seen : Recorded setup xs u) {adv : Nat} (limit : adv ≤ 2^100) :
    adv + 2 + (tape setup xs).length ≤ Calls ∧ (tape setup xs).length ≤ u.length := by
  constructor
  · rw [count]
    exact budget limit seen.ok
  · simpa only [log,List.length_map] using seen.covered.length_le

theorem earlier (seen : Recorded setup xs u) {before after : List Attempt}
    (cut : xs = before ++ after) : log (tape setup before) ⊆ u := by
  apply List.Subset.trans _ seen.covered.subset
  rw [cut]
  intro x hx
  simp only [tape,log,List.map_append,List.flatten_append,List.mem_append] at hx ⊢
  exact hx.imp_right Or.inl

end
end AttemptCounts
