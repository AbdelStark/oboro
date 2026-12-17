import ExtProduct
import MersenneWords

/-! Four independent word accumulators per interpolation coordinate. -/
namespace WordDot
open M31Tower MersenneWords ExtProduct QuadraticAlgebra
noncomputable section
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192

def doubleI (x : C2) : C2 := ⟨x.re+x.re-x.im,x.re+(x.im+x.im)⟩

theorem by_base (x : C2) : doubleI x = base*x := by
  apply QuadraticAlgebra.ext <;>
    simp [doubleI,base,re_mul,im_mul] <;> ring

theorem by_u (x : Q4) : (⟨doubleI x.im,x.re⟩ : Q4) = u*x := by
  apply QuadraticAlgebra.ext <;> simp [by_base,u,re_mul,im_mul]

def baseMap : F →+* Q4 := (algebraMap C2 Q4).comp (algebraMap F C2)

theorem base_mul (s : F) (x : Q4) :
    baseMap s * x =
      (⟨⟨s*x.re.re,s*x.re.im⟩,⟨s*x.im.re,s*x.im.im⟩⟩ : Q4) := by
  apply QuadraticAlgebra.ext <;> apply QuadraticAlgebra.ext <;> simp [baseMap]

theorem half_word (v : F) : (MersenneWords.half v.val : F) = v/2 := by
  rw [eq_div_iff (by decide : (2:F) ≠ 0),mul_two]
  exact (MersenneWords.halve v).2

abbrev Slot := Fin 7 × Fin 3 × Fin 3
def coord (s : Slot) (a : E16 × E16) : F × F :=
  (encode a.1 s.1 s.2.1 s.2.2, encode a.2 s.1 s.2.1 s.2.2)

abbrev Pair := E16 × E16
abbrev Batch := Fin 16 → Pair
abbrev Cap := 1048576

def indices (l : Fin 4) : List (Fin 16) :=
  [⟨l.val,by omega⟩, ⟨l.val+4,by omega⟩,
   ⟨l.val+8,by omega⟩, ⟨l.val+12,by omega⟩]

def split (x : Batch) (l : Fin 4) := (indices l).map x

theorem shuffle {M : Type} [AddCommMonoid M] (x : Batch) (g : Pair → M) :
    (∑ l, ((split x l).map g).sum) = ((List.ofFn x).map g).sum := by
  have per : (List.ofFn indices).flatten.Perm (List.ofFn id) := by decide
  have r := ((per.map x).map g).sum_eq
  simpa only [split,List.map_flatten,List.map_ofFn,List.sum_flatten,List.sum_ofFn,List.map_map,id_eq,
    Function.comp_def] using r

def lane (s : Slot) (a : Pair) : F := (coord s a).1 * (coord s a).2

def part (s : Slot) (x : Batch) (l : Fin 4) : ℕ :=
  chunk (products ((split x l).map (coord s)))

theorem part_ok (s : Slot) (x : Batch) (l : Fin 4) :
    products ((split x l).map (coord s)) < D ∧ part s x l ≤ 2*p+3 ∧
    (part s x l : F) = ((split x l).map (lane s)).sum := by
  have r := block ((split x l).map (coord s)) (by simp [split,indices])
  exact ⟨r.1,r.2.1,by rw [part,r.2.2,List.map_map]; rfl⟩

structure Acc where
  n : ℕ
  a : Fin 4 → ℕ

def Valid (d : Acc) := d.n < Cap ∧ ∀ l, d.a l ≤ p-1+d.n*(2*p+3)
def raw (d : Acc) := ∑ l, d.a l
def start : Acc := ⟨0,fun _ => 0⟩
def update (s : Slot) (d : Acc) (x : Batch) (l : Fin 4) := d.a l + part s x l
def step (s : Slot) (d : Acc) (x : Batch) : Acc :=
  if d.n+1 = Cap then ⟨0,fun l => new64 (update s d x l)⟩ else
    ⟨d.n+1,update s d x⟩

theorem raw_bound (d : Acc) (h : Valid d) : raw d ≤ 4*(p-1+Cap*(2*p+3)) := by
  have hl (l) := (h.2 l).trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ h.1.le) _)
  have s := Finset.sum_le_sum (s := Finset.univ) (fun l _ => hl l)
  simpa [raw] using s

theorem full_step (s : Slot) (d : Acc) (x : Batch) (h : Valid d) :
    (∀ l, update s d x l < D) ∧ Valid (step s d x) ∧
    ∀ l, ((step s d x).a l : F) = (d.a l : F) + (part s x l : F) := by
  have lim (l) : update s d x l ≤ p-1+(d.n+1)*(2*p+3) := by
    rw [add_mul,one_mul,← add_assoc]
    exact Nat.add_le_add (h.2 l) (part_ok s x l).2.1
  have fit (l) : update s d x l < D := lt_of_le_of_lt ((lim l).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ (show d.n+1 ≤ Cap from h.1)) _)) (by decide)
  refine ⟨fit,?_⟩
  unfold step
  split
  · refine ⟨⟨show 0 < Cap by decide,fun l => ?_⟩,fun l => ?_⟩
    · change new64 (update s d x l) ≤ p-1+0*(2*p+3)
      rw [(from64 _ (fit l)).2.2]
      exact Nat.le_pred_of_lt (Nat.mod_lt _ (by decide))
    · change (new64 (update s d x l) : F) = _
      rw [(from64 _ (fit l)).2.2,ZMod.natCast_mod,update,Nat.cast_add]
  · have := h.1
    refine ⟨⟨?_,lim⟩,fun l => Nat.cast_add _ _⟩
    change d.n+1 < Cap
    omega

theorem one (s : Slot) (d : Acc) (x : Batch) (h : Valid d) :
    (raw (step s d x) : F) = (raw d : F) + ((List.ofFn x).map (lane s)).sum := by
  unfold raw
  simp only [Nat.cast_sum,(full_step s d x h).2.2,Finset.sum_add_distrib,
    (part_ok s x _).2.2,shuffle]

theorem many (s : Slot) (xs : List Batch) (d : Acc) (h : Valid d) :
    Valid (xs.foldl (step s) d) ∧ (raw (xs.foldl (step s) d) : F) =
      (raw d : F) + ((xs.flatMap List.ofFn).map (lane s)).sum := by
  induction xs generalizing d with
  | nil => simp [h]
  | cons x xs ih =>
    rw [List.foldl_cons]
    obtain ⟨ok,eq⟩ := ih _ (full_step s d x h).2.1
    refine ⟨ok,?_⟩
    rw [eq,one s d x h,List.flatMap_cons,List.map_append,List.sum_append,add_assoc]

def rest (s : Slot) (tail : List (List Pair)) :=
  total 0 (tail.map fun xs => xs.map (coord s))

theorem rest_ok (s : Slot) (tail : List (List Pair)) (len : tail.length ≤ 4)
    (small : ∀ xs ∈ tail, xs.length ≤ 4) :
    rest s tail ≤ 4*(2*p+3) ∧ (rest s tail : F) = (tail.flatten.map (lane s)).sum := by
  let cells := tail.map (fun xs => xs.map (coord s))
  have ok (c) (hc : c ∈ cells) : c.length ≤ 4 := by
    obtain ⟨xs,hx,rfl⟩ := List.mem_map.mp hc
    simpa using small xs hx
  have fit : cells.length ≤ 4 := by simpa [cells]
  have low : rest s tail ≤ 4*(2*p+3) := by
    have le := List.sum_le_length_nsmul (cells.map fun xs => chunk (products xs)) (2*p+3) (by
      intro n mem
      obtain ⟨xs,hx,rfl⟩ := List.mem_map.mp mem
      exact (block xs (ok xs hx)).2.1)
    rw [List.length_map,smul_eq_mul] at le
    unfold rest total
    rw [ZMod.val_zero,zero_add]
    exact le.trans (Nat.mul_le_mul_right _ fit)
  have hc := (charge 0 cells (by omega) ok)
  have shape : cells.flatten = tail.flatten.map (coord s) := by simp [cells,List.map_flatten]
  refine ⟨low,?_⟩
  change ((total 0 cells) : F) = _
  rw [← ZMod.natCast_mod,← (from64 _ hc.1).2.2,hc.2,ZMod.natCast_zmod_val,zero_add,
    shape,List.map_map]
  rfl

def words (xs : List Batch) (tail : List (List Pair)) (s : Slot) :=
  raw (xs.foldl (step s) start) + rest s tail

def finish (xs : List Batch) (tail : List (List Pair)) : Profile := fun i j k =>
  (new64 (words xs tail (i,j,k)) : F)

theorem final_word (xs : List Batch) (tail : List (List Pair)) (len : tail.length ≤ 4)
    (small : ∀ t ∈ tail, t.length ≤ 4) (s : Slot) :
    words xs tail s < D ∧ (new64 (words xs tail s) : F) =
      ((xs.flatMap List.ofFn ++ tail.flatten).map (lane s)).sum := by
  obtain ⟨ok,eq⟩ := many s xs start (by simp [Valid,start,Cap])
  obtain ⟨limit,rem⟩ := rest_ok s tail len small
  have fit : words xs tail s < D :=
    lt_of_le_of_lt (Nat.add_le_add (raw_bound _ ok) limit) (by decide)
  have init : raw start = 0 := by simp [raw,start]
  refine ⟨fit,?_⟩
  rw [(from64 _ fit).2.2,ZMod.natCast_mod,words,Nat.cast_add,eq,rem,init,Nat.cast_zero,
    zero_add,List.map_append,List.sum_append]

/-- The two vectors of eight per block and a scalar tail.
The split must account for the original pairs in order. -/
theorem exact_dot (xs : List Batch) (tail : List (List Pair)) (len : tail.length ≤ 4)
    (small : ∀ t ∈ tail, t.length ≤ 4) (input : List Pair)
    (shape : xs.flatMap List.ofFn ++ tail.flatten = input) :
    decode (finish xs tail) = (input.map fun p => p.1 * p.2).sum := by
  have sy {M : Type} [AddCommMonoid M] (f : Pair → M) : (input.map f).sum = ∑ i, f (input.get i) := by
    have q := List.map_ofFn (f := input.get) (g := f)
    rw [List.ofFn_get] at q
    rw [q,List.sum_ofFn]
    rfl
  have lanes : finish xs tail =
      ∑ i, encode (input.get i).1 * encode (input.get i).2 := by
    funext i j k
    simp only [Finset.sum_apply,Pi.mul_apply]
    have eq := (final_word xs tail len small (i,j,k)).2
    rw [shape,sy] at eq
    exact eq
  rw [lanes,ExtProduct.dot,sy]

end
end WordDot
