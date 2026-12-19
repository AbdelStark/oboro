import RegistryReplay
import WeightRows
import ParcelInputs

/-! Base symbols for the receiver. The source is built from the full
enrolled BF16 tensor. Row and K padding are chosen here, before taking
any field coordinates or selecting a compact column. -/
namespace WeightBasis
open TileMap (locate)
open ModelImage (Enrolled Image)
open WeightRows (Files Manifest grid pair address)
open FrozenDecoder (Source table blank Reading)
open PlaneBounds (digit planes Pair)
open HashDependencies (Digest Functional)
open JointInputs (History)
open JointPrefix (zeros)
open RowBindings (Index coded)
open M31Tower (F E16)
open CausalEvaluation (Coordinates)
open PublicCircle (embed)
open OracleAddress (Address)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {db : History} {inv pin : Digest} {x : Image} {files : Files} {i : Fin 336}

def cell (x : Image) (files : Files) (t : TileMap.Tile) (j l : ℕ) : Pair :=
  if j < TileMap.rows t then
    pair (grid x t.role)
      (if l < TileMap.k t.role then (files t.role)[address t j l]?.getD 0 else 0)
  else blank

def sources (x : Image) (files : Files) (i : Fin 336) : Source :=
  let t := locate i
  { low := TileMap.low t, high := TileMap.high t
    width := TileMap.width t.role, k := TileMap.k t.role
    rows := TileMap.rows t, digits := ModelImage.digits x t.role
    w := fun u l a =>
      cell x files t ((ProductReplay.blocks (zeros (TileMap.low t)) (zeros (TileMap.high t)))
        (u,l)).val a.val }

theorem placed (x : Image) (files : Files) : WeightRows.Registered files x (sources x files) := by
  refine ⟨fun _ => ⟨rfl,rfl,rfl,rfl,rfl,rfl⟩,?_⟩
  intro i j a
  let t := locate i
  let b := ProductReplay.blocks (zeros (TileMap.low t)) (zeros (TileMap.high t))
  change cell x files t (b (b.symm j.val)).val a.val = _
  have live : j.val.val < TileMap.rows t := j.property
  refine (congrArg (fun z => cell x files t z.val a.val) (b.apply_symm_apply j.val)).trans ?_
  change cell x files t j.val.val a.val = _
  unfold cell
  exact ite_eq_left live

theorem unused (reg : Enrolled db inv pin x) (file : Manifest db x files)
    (i : Fin 336) (a : Fin 8) (late : (sources x files i).digits ≤ a.val)
    (j : ℕ)
    (l : Index (sources x files i).width) : digit (cell x files (locate i) j l.val) a = 0 := by
  by_cases live : j < TileMap.rows (locate i)
  · have fits : j < 2^((zeros (TileMap.low (locate i))++zeros (TileMap.high (locate i))).length) := by
      simp only [List.length_append,zeros,List.length_replicate,(TileMap.dyadic _).2.2.2.1]
      exact live.trans_le (TileMap.dyadic _).2.1
    let row : CatalogRows.Live (sources x files i) := ⟨⟨j,fits⟩,live⟩
    have pad := (WeightRows.layout reg file (placed x files)).unused i row a late l
    unfold planes at pad
    have eq := congrArg (fun q => digit q a) ((placed x files).physical i row l)
    rw [cell,ite_eq_left live]
    exact eq.symm.trans pad
  · rw [cell,ite_eq_right live]
    simp [blank,digit]

def weight (x : Image) (files : Files) (i : Fin 336) (a : Fin 8) (u l k : ℕ) : F :=
  (digit (cell x files (locate i) (u*2^TileMap.low (locate i)+l) k) a : F)

def Lifted (x : Image) (files : Files) (i : Fin 336) {g : TableShape.Geometry}
    (m : TableShape.Model 5114 (sources x files i).width (Fin 8193) g) :=
  ∀ a u l k, m.w a u l k = embed (weight x files i a u.val l.val k.val)

variable {rows : List Reading} (b : Coordinates (table (sources x files i) rows))

theorem lifted : Lifted x files i b.data := by
  have aux : ∀ {g h : TableShape.Geometry}
      {l : TableShape.Model 5114 (sources x files i).width (Fin 8193) g}
      {r : TableShape.Model 5114 (sources x files i).width (Fin 8193) h},
      g = h → HEq l r → Lifted x files i r → Lifted x files i l := by
    intro g h l r shape same
    subst h
    cases eq_of_heq same
    exact id
  refine aux (TableShape.same b.low b.high b.count) b.same ?_
  intro a u l k
  let t := locate i
  change (digit (cell x files t ((ProductReplay.blocks (zeros (TileMap.low t))
    (zeros (TileMap.high t))) (u,l)).val k.val) a : E16) = _
  have off := ProductReplay.offset (zeros (TileMap.low t)) (zeros (TileMap.high t)) u l
  have n : (zeros (TileMap.low t)).length = TileMap.low t := by simp [zeros]
  refine (congrArg (fun j => (digit (cell x files t j k.val) a : E16)) off).trans ?_
  rw [weight,map_intCast]
  exact congrArg (fun m => (digit (cell x files t (u.val*2^m+l.val) k.val) a : E16)) n

def matrix (b : Coordinates (table (sources x files i) rows)) (a : Fin 8)
    (u : Index b.hi.length) (l : Index b.lo.length) (k : Index (sources x files i).width) :=
  weight x files i a u.val l.val k.val

theorem embedded : b.data.w = fun a u l k => embed (matrix b a u l k) := by
  funext a u l k
  exact lifted b a u l k

theorem outside (reg : Enrolled db inv pin x) (file : Manifest db x files)
    (a : Fin 8) (u : Index b.hi.length) (l : Index b.lo.length)
    (k : Index (sources x files i).width)
    (omitted : (sources x files i).digits ≤ a.val ∨
      RegistryStream.occupied (sources x files i).rows b.lo.length ≤ u.val) :
    matrix b a u l k = 0 := by
  unfold matrix weight
  rcases omitted with late | high
  · rw [unused reg file i a late,Int.cast_zero]
  · have low : b.lo.length = TileMap.low (locate i) :=
      (RegistryReplay.lengths b).1
    have past : ¬ u.val*2^TileMap.low (locate i)+l.val < TileMap.rows (locate i) := by
      have empty := mt (RegistryStream.live (sources x files i).rows b.lo.length u.val).mpr
        (Nat.not_lt.mpr high)
      change ¬ u.val * 2^b.lo.length < TileMap.rows (locate i) at empty
      have same := congrArg (fun n => u.val*2^n) low
      omega
    rw [cell,ite_eq_right past]
    simp [blank,digit]

def raw : HashDependencies.Layout Address Digest where
  chain _ y := y
  fiber _ y := [y]
  inputs _ := []
  previous _ := 0
  contains _ _ := List.mem_singleton_self _

theorem unique (safe : ¬ AuthenticatedGraph.Alias db) : ¬ raw.Collides db := by
  rintro ⟨⟨a,u⟩,ha,⟨b,v⟩,hb,diff,eq⟩
  have e : u = v := eq.elim id id
  subst v
  exact safe ⟨a,b,u,ha,hb,diff⟩

def symbols (b : Coordinates (table (sources x files i) rows))
    (shape : BaseColumns.Shape b.hi.length) (j : ℕ) (p : shape.Physical) : F :=
  if h : j < 2^OpeningReplay.Width 0 then
    coded (RingHom.id F) (OpeningReplay.Width 0) ((sources x files i).width+b.lo.length)
      (BaseColumns.row b.lo.length b.hi.length (sources x files i).width (matrix b)
        (shape.address p)) ⟨j,h⟩
  else 0

def Complete (db : History) (src : ℕ) (root : Digest)
    (b : Coordinates (table (sources x files i) rows))
    (shape : BaseColumns.Shape b.hi.length) :=
  BaseColumns.Bundle db src (OpeningReplay.Width 0) root (symbols b shape)
    (List.range (2^(OpeningReplay.Width 0)))

def registered (reg : Enrolled db inv pin x) (file : Manifest db x files)
    (b : Coordinates (table (sources x files i) rows)) {src : ℕ} {root : Digest}
    (full : Complete db src root b (RegistryReplay.columns reg ((placed x files).shape i) b))
    (fn : Functional db) (safe : ¬ AuthenticatedGraph.Alias db) :
    ParcelInputs.Registered db src b (RegistryReplay.columns reg ((placed x files).shape i) b) root where
  layout := raw
  fn := fn
  safe := unique safe
  w := matrix b
  matrix := embedded b
  all := symbols b _
  full := full
  registered := by
    intro j p
    rw [symbols,dite_eq_left j.isLt]
    rfl
  padding := by
    intro a late u l k
    exact outside b reg file a u l k (Or.inl (le_trans
      (RegistryReplay.columns reg ((placed x files).shape i) b).fit late))

/-- Keep exactly the transmitted cells of a physical column. -/
def compact {h : ℕ} (a : BaseColumns.Shape h) (v : a.Physical → F) (p : a.Sent) : F :=
  let q : Fin a.digits × Fin a.occupied := finProdFinEquiv.symm p
  v (finProdFinEquiv (q.1.castLE a.fit,q.2.castLE a.rows))

theorem restored (reg : Enrolled db inv pin x) (file : Manifest db x files) (j : ℕ) :
    let a := RegistryReplay.columns reg ((placed x files).shape i) b
    a.cell (compact a (symbols b a j)) = symbols b a j := by
  intro a
  funext p
  obtain ⟨⟨d,u⟩,rfl⟩ := (finProdFinEquiv (m := a.height) (n := 2^b.hi.length)).surjective p
  by_cases live : d.val < a.digits ∧ u.val < a.occupied
  · simp [BaseColumns.Shape.cell,compact,live]
  · have pad : a.digits ≤ d.val ∨ a.occupied ≤ u.val := by omega
    have zero := fun l k => outside b reg file (d.castLE a.depth) u l k pad
    simp [BaseColumns.Shape.cell,live,symbols,BaseColumns.Shape.address,
      coded,IndexedSteps.dot,BaseColumns.row,zero]

end
end WeightBasis
