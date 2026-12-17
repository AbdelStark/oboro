import RankOffsets

/-! Compare the word-level start iterator, including the stop bit,
to the schedule selected by the packed frame. -/
namespace MaskIterator
open ScheduleDirectory
noncomputable section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

variable {m w b j : ℕ} {ls : List ℕ}

/-- Clearing the lowest bit leaves precisely the higher starts. -/
theorem clear (hit : m.testBit b = true) (low : ∀ i < b, m.testBit i = false)
    (j : ℕ) : (m &&& (m-1)).testBit j = (m.testBit j && decide (b < j)) := by
  induction b generalizing m j with
  | zero =>
    simp only [Nat.testBit_zero,decide_eq_true_eq] at hit
    rw [Nat.testBit_and]
    cases j with
    | zero =>
      have even : (m-1)%2 ≠ 1 := by omega
      simp [Nat.testBit_zero,even]
    | succ j =>
      have same : (m-1)/2 = m/2 := by omega
      simp [Nat.testBit_succ,same]
  | succ b ih =>
    have even := low 0 (Nat.succ_pos b)
    have half : (m-1)/2 = m/2 - 1 := by
      simp [Nat.testBit_zero] at even
      omega
    cases j with
    | zero => rw [Nat.testBit_and,even]; rfl
    | succ j =>
      rw [Nat.testBit_succ] at hit
      have below (i : ℕ) (less : i < b) : (m/2).testBit i = false :=
        (Nat.testBit_succ m i).symm.trans (low _ (Nat.succ_lt_succ less))
      have ok := ih hit below j
      rw [Nat.testBit_and] at ok
      rw [Nat.testBit_and,Nat.testBit_succ,Nat.testBit_succ,half,ok]
      simp

structure Lists (m : ℕ) (ls : List ℕ) : Prop where
  order : ls.Pairwise (· < ·)
  bits : ∀ i, m.testBit i = true ↔ i ∈ ls

theorem lowest (ok : Lists m (b::ls)) :
    m.testBit b = true ∧ ∀ i < b, m.testBit i = false := by
  refine ⟨(ok.bits b).mpr List.mem_cons_self,?_⟩
  intro i h
  by_contra no
  have found := (ok.bits i).mp (by simpa using no)
  rcases List.mem_cons.mp found with rfl|later
  · exact lt_irrefl _ h
  · exact lt_asymm h ((List.pairwise_cons.mp ok.order).1 i later)

theorem step (ok : Lists m (b::ls)) :
    m.trailingZeros = b ∧ Lists (m &&& (m-1)) ls := by
  obtain ⟨hit,low⟩ := lowest ok
  obtain ⟨before,rest⟩ := List.pairwise_cons.mp ok.order
  refine ⟨Nat.trailingZeros_eq_of_testBit hit low,rest,fun i => ?_⟩
  rw [clear hit low,Bool.and_eq_true,decide_eq_true_eq,ok.bits,List.mem_cons]
  exact ⟨fun h => h.1.resolve_left h.2.ne',fun h => ⟨.inr h,before _ h⟩⟩

def marks (m : ℕ) := (List.range 15).filter (fun j => m.testBit j)

theorem below (size : m < 2^w) (i : ℕ) (hit : m.testBit i = true) : i < w := by
  by_contra no
  have limited := size.trans_le (Nat.pow_le_pow_right (by decide) (le_of_not_gt no))
  rw [Nat.testBit_lt_two_pow limited] at hit
  contradiction

def initial (m w : ℕ) := m ||| (1 <<< w)

theorem word (size : m < 2^w) (fits : w ≤ 15) :
    initial m w < 2^16 ∧ Lists (initial m w) (marks m ++ [w]) := by
  have high : 2^w < 2^16 := Nat.pow_lt_pow_right (by decide) (by omega)
  simp only [initial,Nat.shiftLeft_eq,Nat.one_mul]
  refine ⟨Nat.or_lt_two_pow (size.trans high) high,?_,?_⟩
  · refine List.pairwise_append.mpr ⟨List.pairwise_lt_range.filter _,by simp,?_⟩
    intro i hi j hj
    rw [List.mem_singleton.mp hj]
    exact below size i (List.mem_filter.mp hi).2
  · intro i
    simp only [marks,Nat.testBit_or,Bool.or_eq_true,Nat.testBit_two_pow,decide_eq_true_eq,
      List.mem_append,List.mem_filter,List.mem_range,List.mem_singleton]
    exact or_congr ⟨fun h => ⟨(below size _ h).trans_le fits,h⟩,And.right⟩ eq_comm

/-- Stop at the width bit. The last fuel slot must also observe it. -/
def ranges (w : ℕ) : ℕ → ℕ → Option (List (ℕ × ℕ))
  | 0,_ => none
  | fuel+1,m =>
    if m.trailingZeros = w then some []
    else
      let rest := m &&& (m-1)
      (ranges w fuel rest).map ((m.trailingZeros,rest.trailingZeros) :: ·)

def spans (w : ℕ) : List ℕ → List (ℕ × ℕ)
  | [] => []
  | i::xs => (i,(xs ++ [w]).headD w) :: spans w xs

theorem leading (ok : Lists m (ls ++ [w])) :
    m.trailingZeros = (ls ++ [w]).headD w := by
  cases ls with
  | nil => exact (step ok).1
  | cons _ _ => exact (step ok).1

theorem walk {fuel : ℕ} (ok : Lists m (ls ++ [w])) (space : ls.length < fuel) :
    ranges w fuel m = some (spans w ls) := by
  induction ls generalizing fuel m with
  | nil =>
    cases fuel with
    | zero => omega
    | succ k => rw [ranges, (step ok).1, ite_eq_left rfl,spans]
  | cons i xs ih =>
    cases fuel with
    | zero => omega
    | succ k =>
      have lt := (List.pairwise_append.mp ok.order).2.2 i List.mem_cons_self w (by simp)
      obtain ⟨hit,next⟩ := step ok
      have rest := ih next (Nat.lt_of_succ_lt_succ space)
      simp only [ranges,hit,ite_eq_right lt.ne,leading next,rest,Option.map_some,spans]

theorem complete (size : m < 2^w) (fits : w ≤ 15) :
    ranges w 16 (initial m w) = some (spans w (marks m)) := by
  apply walk (word size fits).2
  have bound : (marks m).length ≤ 15 :=
    (List.length_filter_le _ (List.range 15)).trans_eq List.length_range
  omega

def select (i : ℕ) (xs : List (ℕ × ℕ)) :=
  xs.foldl (fun g r => if r.1 ≤ i ∧ i < r.2 then some r.1 else g) none

theorem assigned (i : ℕ) (inGrid : i < w) (xs : List ℕ) (prev : Option ℕ) :
    (spans w xs).foldl (fun g r => if r.1 ≤ i ∧ i < r.2 then some r.1 else g) prev =
    xs.foldl (fun g b => if b ≤ i then some b else g) prev := by
  induction xs generalizing prev with
  | nil => rfl
  | cons b tail ih =>
    rw [spans,List.foldl_cons,ih,List.foldl_cons]
    by_cases earlier : i < (tail ++ [w]).headD w
    · simp only [earlier,and_true]
    cases tail with
    | nil => exact False.elim (earlier inGrid)
    | cons j xs =>
      have hit : j ≤ i := le_of_not_gt earlier
      simp only [List.foldl_cons,ite_eq_left hit]

def expanded (sp : List (ℕ × ℕ)) (w : ℕ) : GroupedPoint.Schedule := fun j => do
  guard (j.val < w)
  let a ← select j.val sp
  guard (a ≤ j.val)
  FrozenDecoder.start a

theorem decoded (k : Key) :
    let m := k.2.val+1
    let w := width k
    ranges w 16 (initial m w) = some (spans w (marks m)) ∧
    expanded (spans w (marks m)) w = decode k := by
  have bound : k.2.val+1 < 2^(width k) := by
    have := k.2.isLt
    unfold width
    omega
  refine ⟨complete bound (by unfold width; omega),?_⟩
  funext j
  simp only [expanded,decode,starts,List.foldl_toArray,guard]
  split
  · next valid =>
    unfold select
    rw [assigned _ valid]
    rfl
  · rfl

theorem covered (ok : (ls++[w]).Pairwise (· < ·)) :
    ∀ q ∈ spans w ls, q.1 < q.2 ∧ q.2 ≤ w := by
  induction ls with
  | nil => simp [spans]
  | cons i xs ih =>
    obtain ⟨less,sorted⟩ := List.pairwise_cons.mp ok
    intro q found
    rcases List.mem_cons.mp found with rfl|later
    · cases xs with
      | nil => exact ⟨less w (by simp),le_rfl⟩
      | cons j ys =>
        have bound := (List.pairwise_cons.mp sorted).1 w (by simp)
        exact ⟨less j List.mem_cons_self,bound.le⟩
    · exact ih sorted q later

theorem ordered (w : ℕ) (xs : List ℕ) : (spans w xs).map Prod.fst = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => rw [spans,List.map_cons,ih]

theorem keys (size : m < 2^w) (fits : w ≤ 15) {sp : List (ℕ × ℕ)}
    (ok : ranges w 16 (initial m w) = some sp) :
    sp.map Prod.fst = marks m ∧
    (sp.map Prod.fst).Pairwise (· < ·) ∧
    ∀ q ∈ sp, q.1 < q.2 ∧ q.2 ≤ w := by
  rw [complete size fits] at ok
  cases ok
  have sort := (word size fits).2.order
  rw [ordered]
  exact ⟨rfl,(List.pairwise_append.mp sort).1,covered sort⟩

theorem multiplier {K P : Type} [Field K] (rows : List K)
    (x : GroupedPoint.Challenges rows.length P → K) (z : K) (k : Key)
    {sp : List (ℕ × ℕ)}
    (run : ranges (width k) 16 (initial (k.2.val+1) (width k)) = some sp) :
    dot rows x z (expanded sp (width k)) =
      RankedFactors.evalMask rows x z (decode k) := by
  obtain ⟨eq,same⟩ := decoded k
  rw [eq] at run
  cases run
  rw [same,reversed_dot]

end
end MaskIterator
