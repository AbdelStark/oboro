import CompactCells

/-! From compact segment bytes to the authenticated Q44 bundles.
Digest membership uses exactly the salted and restored column. -/
namespace CompactPaths
open CompactCells
open OracleAddress (Address)
open FieldPrefix (Digest)
open JointInputs (History)
open M31Tower (F E16)
open Q44Paths (Nodes Walk plan dedup)
open ColumnCells (u32 u64)
open ReachableColumns (salted)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512
variable {m n h r s d src : ℕ} {db : History} {root : Digest} {queries : List ℕ}

def nodes (js : Fin m → ℕ) (hash : Fin m → Digest) : Nodes :=
  List.ofFn fun i => (js i,hash i)

structure Plan (n : ℕ) (queries : List ℕ) (js : Fin m → ℕ) : Prop where
  range : ∀ j ∈ queries, j < 2^n
  order : ∃ sorted, sorted.Perm queries ∧ sorted.Pairwise (· ≤ ·) ∧ List.ofFn js = dedup sorted

variable {js : Fin m → ℕ}

theorem distinct (ok : Plan n queries js) : Function.Injective js := by
  obtain ⟨_,_,asc,eq⟩ := ok.order
  exact List.nodup_ofFn.mp (eq.symm ▸ (Q44Paths.strict asc).nodup)

theorem scheduled (ok : Plan n queries js) (hash : Fin m → Digest) :
    (∀ i, i ∈ queries ↔ i ∈ (nodes js hash).map Prod.fst) ∧
    Q44Paths.Ordered 0 (nodes js hash) ∧ (∀ a ∈ nodes js hash, a.1 < 2^n) := by
  obtain ⟨_,perm,asc,eq⟩ := ok.order
  refine plan perm asc ok.range ?_
  rw [nodes,List.map_ofFn]
  exact eq

open Classical in
def lookup (js : Fin m → ℕ) (cells : Fin (m*r) → F) (i : ℕ) : Fin r → F :=
  if h : ∃ k, js k = i then part cells h.choose else 0

theorem at_slot (ok : Plan n queries js) (cells : Fin (m*r) → F) (k : Fin m) :
    lookup js cells (js k) = part cells k := by
  have yes : ∃ j, js j = js k := ⟨k,rfl⟩
  rw [lookup,dite_eq_left yes,distinct ok yes.choose_spec]

structure Accepted (db : History) (src n : ℕ) (root : Digest) (queries : List ℕ)
    (js : Fin m → ℕ) (restore : (Fin r → F) → (Fin d → F))
    (bs : List Bool) (a : Segment s m r) : Prop where
  bytes : decode s m r bs = some a
  order : Plan n queries js
  run : ∃ hash last, (∀ k, ∃ x : Address, (x,hash k) ∈ db ∧ OracleAddress.wire x =
    salted (u32 src) (u32 d) (u64 (js k)) (a.salts k)
      (BaseColumns.pack 32 (restore (part a.cells k)))) ∧
    Walk OracleAddress.wire db n (nodes js hash) (List.ofFn a.siblings) last ∧
    last.head?.map Prod.snd = some root

variable {bs : List Bool} {a : Segment s m r} {restore : (Fin r → F) → (Fin d → F)}

theorem restored (ok : Accepted db src n root queries js restore bs a) :
    BaseColumns.Bundle db src n root (fun j => restore (lookup js a.cells j)) queries := by
  obtain ⟨hash,last,leaf,walk,finish⟩ := ok.run
  obtain ⟨same,ordered,fits⟩ := scheduled ok.order hash
  refine ⟨_,_,_,same,ordered,fits,?_,walk,finish⟩
  intro i v mem
  obtain ⟨k,hk⟩ := List.mem_ofFn.mp mem
  change (js k,hash k) = (i,v) at hk
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj hk
  obtain ⟨x,seen,eq⟩ := leaf k
  refine ⟨x,a.salts k,seen,?_⟩
  simp only [at_slot ok.order]
  exact eq

theorem unique {b : Segment s m r} {bs' : List Bool}
    (first : Accepted db src n root queries js restore bs a)
    (second : Accepted db src n root queries js restore bs' b) (same : bs = bs') : a = b :=
  Option.some.inj (first.bytes.symm.trans (same.symm ▸ second.bytes))

theorem base (shape : BaseColumns.Shape h) {data : Segment s m (shape.digits * shape.occupied)}
    (ok : Accepted db src n root queries js shape.cell bs data) :
    BaseColumns.Bundle db src n root (fun j => shape.cell (lookup js data.cells j)) queries :=
  restored ok

theorem successor {data : Segment s m (r*16)}
    (ok : Accepted db src n root queries js id bs data) :
    ColumnCells.Bundle OracleAddress.wire src db n root
      (fun j => asColumn (lookup js data.cells j)) queries := by
  obtain ⟨xs,ys,todo,same,ordered,fits,leaf,walk,finish⟩ := restored ok
  refine ⟨xs,ys,todo,same,ordered,fits,?_,walk,finish⟩
  intro i v mem
  obtain ⟨x,salt,seen,eq⟩ := leaf i v mem
  refine ⟨x,salt,seen,?_⟩
  simp only [id_eq,leaf_cells] at eq
  exact eq

open RowBindings (Index)
open OpeningReplay (Width)
open OpeningReplay (points)
theorem folded {l : Fin 3} {z : Address} {data : Segment s m (16*16)}
    (ok : Accepted db (src + l.val + 1) (Width l.succ)
      (ReachableColumns.get z.val 145) queries js id bs data)
    (i : Index (Width l.succ)) (mem : i.val ∈ queries) (zs : Fin 4 → E16) :
    QueryFrames.RawRead db (RowBindings.folded (points zs) (PcsTransition.reader src l z) i)
      (∑ j : Index (points zs).length, CircleGenerator.eqRow (points zs) j.val *
        asColumn (lookup js data.cells i.val) j) := by
  apply QueryFrames.bundled (successor ok) i mem

end
end CompactPaths
