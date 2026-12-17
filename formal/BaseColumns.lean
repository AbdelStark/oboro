import QueryFrames

/-! Binding of public M31 columns under the complete registered
level-zero tree, followed by linearity of the indexed row fold. -/
namespace BaseColumns
open HashDependencies ReachableColumns Q44Paths
open JointInputs (History)
open OracleAddress (Address)
open M31Tower (F E16)
open CircleGenerator (generator gen powers basis eqRow)
open RowBindings (Index coded)
open CircleSpace (Coeff)
open Finset
noncomputable section
set_option maxHeartbeats 750000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

open ColumnCells (u32 u64)

variable {bits r n src j : ℕ} {root : Digest} {db : History}

def pack (bits : ℕ) (v : Fin r → F) : List Bool :=
  List.ofFn fun i : Fin (r * bits) =>
    let p : Fin r × Fin bits := finProdFinEquiv.symm i
    (v p.1).val.testBit p.2.val

/-- Applies to 31-bit packed transport words and the 32-bit leaf words. -/
theorem injective (wide : 31 ≤ bits) : Function.Injective (pack (r := r) bits) := by
  intro v w same
  have eq := List.ofFn_injective same
  funext i
  apply ZMod.val_injective
  apply Nat.eq_of_testBit_eq
  intro k
  by_cases hk : k < bits
  · have h := congrFun eq (finProdFinEquiv (i,⟨k,hk⟩))
    simp only [Equiv.symm_apply_apply] at h
    exact h
  · have hi : 2^31 ≤ 2^k := Nat.pow_le_pow_right (by decide) (by omega)
    have a := ZMod.val_lt (v i)
    have b := ZMod.val_lt (w i)
    unfold M31Tower.p at a b
    rw [Nat.testBit_lt_two_pow (by omega : (v i).val < 2^k),
      Nat.testBit_lt_two_pow (by omega : (w i).val < 2^k)]

open Classical in
private def decode (r : ℕ) (xs : List Bool) : Option (Fin r → F) :=
  if h : ∃ v, pack 32 v = xs then some h.choose else none

private theorem roundtrip (v : Fin r → F) : decode r (pack 32 v) = some v := by
  have hit : ∃ w, pack 32 w = pack 32 v := ⟨_,rfl⟩
  rw [decode,dite_eq_left hit,injective (by decide : 31 ≤ 32) hit.choose_spec]

private def leaf (src r j : ℕ) (x : Address) :=
  leafValue (u32 src) (u32 r) (u64 j) r (decode r) x.val

/-- The same predicate serves both a registrar's full list and a
receiver's subset, with the original padded cells in either case. -/
def Bundle (db : History) (src n : ℕ) (root : Digest) (v : ℕ → Fin r → F)
    (queries : List ℕ) :=
  ∃ xs ys todo, (∀ i, i ∈ queries ↔ i ∈ xs.map Prod.fst) ∧
    Ordered 0 xs ∧ (∀ a ∈ xs, a.1 < 2^n) ∧
    (∀ i h, (i,h) ∈ xs → ∃ x salt, (x,h) ∈ db ∧ OracleAddress.wire x =
      salted (u32 src) (u32 r) (u64 i) salt (pack 32 (v i))) ∧
    Walk OracleAddress.wire db n xs todo ys ∧ ys.head?.map Prod.snd = some root

variable {v w : ℕ → Fin r → F} {qs : List ℕ}

private theorem read (s : Layout Address Digest)
    (valid : Bundle db src n root v qs) (mem : j ∈ qs) :
    Runs s db (path OracleAddress.wire (leaf src r j) (directions j n) root) (v j) := by
  obtain ⟨_,_,_,indices,ok,bound,opened,walk,check⟩ := valid
  refine authenticated s (leaf src r) v indices ok bound ?_ walk check mem
  intro i h member
  obtain ⟨x,salt,seen,eq⟩ := opened _ _ member
  refine .leafNode seen ?_
  have size : (pack 32 (v i)).length = 32 * r := by
    rw [pack,List.length_ofFn,Nat.mul_comm]
  unfold OracleAddress.wire at eq
  rw [leaf,eq,leaf_payload _ _ _ _ _ _ size,roundtrip]

theorem binding {s : Layout Address Digest} (fn : Functional db) (safe : ¬ s.Collides db)
    (full : Bundle db src n root v (List.range (2^n)))
    (opened : Bundle db src n root w qs) (i : Index n) (mem : i.val ∈ qs) :
    w i.val = v i.val :=
  Runs.unique s fn safe (read s opened mem) (read s full (List.mem_range.mpr i.isLt))

section Fold
variable {K : Type} [Field K] (ι : F →+* K) {b k : ℕ}

private theorem generator_map (n b : ℕ) (i : Index n) (a : Index b) :
    ι (generator (RingHom.id F) n b i a) = generator ι n b i a := by
  let p := PublicCircle.point n i.val
  change ι (basis (powers p.im p.re b) a.val) = basis (powers (ι p.im) (ι p.re) b) a.val
  suffices ∀ (x y : F) (m u : ℕ), ι (basis (powers y x m) u) =
      basis (powers (ι y) (ι x) m) u from this _ _ _ _
  intro x y m
  induction m generalizing x y with
  | zero => intro u; simp [powers,basis]
  | succ m ih =>
    intro u
    rw [powers,powers,basis,basis,map_mul,ih]
    simp only [CircleDistance.dbl,map_add,map_mul,map_neg,map_one,apply_ite ι]

/-- Row combinations in the extension field commute with M31 coding. -/
theorem encode {J : Type} [Fintype J] (a : J → Coeff F b) (α : J → K) (i : Index n) :
    coded ι n b (fun j => ∑ h, α h * ι (a h j)) i =
      ∑ h, α h * ι (coded (RingHom.id F) n b (a h) i) := by
  simp only [coded,IndexedSteps.dot,mul_sum,map_sum,map_mul,generator_map]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => mul_left_comm _ _ _

def row (lo hi k : ℕ) (w : Fin 8 → Index hi → Index lo → Index k → F)
    (j : Fin 8 × Index hi) : Coeff F (k+lo) :=
  fun i =>
    let p := (ProductReplay.columns lo k).symm i
    w j.1 j.2 p.1 p.2

theorem indexed (lo hi : List K) (z : K)
    (w : Fin 8 → Index hi.length → Index lo.length → Index k → F) (i : Index n) :
    coded ι n (k+lo.length)
        (ProductReplay.weights lo hi z (fun a h l j => ι (w a h l j))) i =
      ∑ d, ∑ h, z^d.val * eqRow hi h.val *
        ι (coded (RingHom.id F) n (k+lo.length) (row lo.length hi.length k w (d,h)) i) := by
  have eq := encode ι (row lo.length hi.length k w)
    (fun p => z^p.1.val * eqRow hi p.2.val) i
  simp only [Fintype.sum_prod_type] at eq
  exact eq

/-- The compact wire omits zero cells inside the registered rectangle.
The common polynomial also has zero planes outside that rectangle. -/
structure Shape (h : ℕ) where
  digits : ℕ
  height : ℕ
  occupied : ℕ
  fit : digits ≤ height
  depth : height ≤ 8
  rows : occupied ≤ 2^h

namespace Shape
variable {h : ℕ} (s : Shape h)

abbrev Physical := Fin (s.height * 2^h)
abbrev Sent := Fin (s.digits * s.occupied)

def cell (v : s.Sent → F) (p : s.Physical) : F :=
  let q : Fin s.height × Index h := finProdFinEquiv.symm p
  if live : q.1.val < s.digits ∧ q.2.val < s.occupied then
    v (finProdFinEquiv (⟨q.1.val,live.1⟩,⟨q.2.val,live.2⟩))
  else 0

def extend (v : s.Physical → F) (d : Fin 8) (u : Index h) : F :=
  if hd : d.val < s.height then v (finProdFinEquiv (⟨d.val,hd⟩,u)) else 0

theorem live (v : s.Sent → F) (d : Fin 8) (u : Index h)
    (hd : d.val < s.digits) (hu : u.val < s.occupied) :
    s.extend (s.cell v) d u = v (finProdFinEquiv (⟨d.val,hd⟩,⟨u.val,hu⟩)) := by
  simp [extend,hd.trans_le s.fit,cell,hd,hu]

theorem omitted (v : s.Sent → F) (d : Fin 8) (u : Index h)
    (pad : s.digits ≤ d.val ∨ s.occupied ≤ u.val) : s.extend (s.cell v) d u = 0 := by
  by_cases hd : d.val < s.height
  · have no : ¬ (d.val < s.digits ∧ u.val < s.occupied) := by omega
    simp [extend,hd,cell,no]
  · simp [extend,hd]

def address (p : s.Physical) : Fin 8 × Index h :=
  let q : Fin s.height × Index h := finProdFinEquiv.symm p
  (q.1.castLE s.depth,q.2)

end Shape

variable (lo hi : List K) (z : K) (s : Shape hi.length)
    (w : Fin 8 → Index hi.length → Index lo.length → Index k → F)

def folded (s : Shape hi.length) (v : s.Sent → F) :=
  ∑ d, ∑ u, z^d.val * eqRow hi u.val * ι (s.extend (s.cell v) d u)

theorem symbol {layout : Layout Address Digest} (fn : Functional db)
    (safe : ¬ layout.Collides db) (i : Index n) (mem : i.val ∈ qs)
    (all : ℕ → s.Physical → F) (data : ℕ → s.Sent → F)
    (full : Bundle db src n root all (List.range (2^n)))
    (opened : Bundle db src n root (fun j => s.cell (data j)) qs)
    (registered : ∀ j : Index n, ∀ p : s.Physical,
      all j.val p = coded (RingHom.id F) n (k+lo.length)
        (row lo.length hi.length k w (s.address p)) j)
    (padding : ∀ d : Fin 8, s.height ≤ d.val → ∀ u l x, w d u l x = 0) :
    folded ι hi z s (data i.val) =
      coded ι n (k+lo.length)
        (ProductReplay.weights lo hi z (fun a h l j => ι (w a h l j))) i := by
  rw [indexed,folded,binding fn safe full opened i mem]
  refine sum_congr rfl fun d _ => sum_congr rfl fun u _ => ?_
  by_cases hd : d.val < s.height
  · simp only [Shape.extend,dite_eq_left hd,registered,Shape.address,Equiv.symm_apply_apply]
    rfl
  · simp [Shape.extend,hd,coded,IndexedSteps.dot,row,padding d (by omega)]

end Fold

open PublicCircle (embed)
open OpeningReplay (Width)

private theorem coerced {b : ℕ} (same : b = 18) (a : Coeff E16 b) (i : Index (Width 0)) :
    coded embed (Width 0) 18 (Handoff.shift same a) i = coded embed (Width 0) b a i := by
  subst b
  rfl

/-- At the handoff the verifier uses only the opened M31 column.
Its folded value is the required symbol of the full registered word. -/
theorem first {layout : Layout Address Digest} (fn : Functional db) (safe : ¬ layout.Collides db)
    {e : JointPrefix.Dispute} (b : Handoff.Boundary e) (log : History) (r : E16)
    (out : Digest) (next : ℕ) (s : Shape b.hi.length)
    (w : Fin 8 → Index b.hi.length → Index b.lo.length → Index e.width → F)
    (matrix : b.model.w = fun d u l x => embed (w d u l x))
    (i : Index (Width 0)) (mem : i.val ∈ qs)
    (all : ℕ → s.Physical → F) (data : ℕ → s.Sent → F)
    (full : Bundle db src (Width 0) root all (List.range (2^(Width 0))))
    (opened : Bundle db src (Width 0) root (fun j => s.cell (data j)) qs)
    (registered : ∀ j : Index (Width 0), ∀ p : s.Physical,
      all j.val p = coded (RingHom.id F) (Width 0) (e.width+b.lo.length)
        (row b.lo.length b.hi.length e.width w (s.address p)) j)
    (padding : ∀ d : Fin 8, s.height ≤ d.val → ∀ u l x, w d u l x = 0) :
    QueryFrames.RawRead db ((b.claim log r out next).initial.src i)
      (folded embed b.hi b.z s (data i.val)) := by
  rw [symbol embed b.lo b.hi b.z s w fn safe i mem all data full opened registered padding,
    ← matrix, ← coerced b.width]
  intro _
  exact .done _

end
end BaseColumns
