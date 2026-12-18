import CatalogWire

/-! Obtain the bounds used by the row test from the independent
registrar and the receiver's OBNX check on the untrimmed log. -/
namespace CatalogRows
open HashDependencies (Digest)
open JointInputs (History)
open TileMap (locate)
open ModelImage (Image Enrolled Shape route anchors dimensions)
open EmbeddingPaths (Pin)
open FrozenDecoder (Source Reading table fromBytes)
open DecodedProjection (Row weight)
open PlaneBounds (planes Covers)
open CatalogWire (Key Exact Bounds blank width count select norms encode)
open Bf16Grid (Word Represents)
open RowBindings (Index)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {x : Image} {tape db : History} {m pin inv : Digest} {src : Fin 336 → Source}

abbrev Live (s : Source) := { j : Row (table s []) // j.val < s.rows }

def cells (s : Source) (j : Live s) := weight (table s []) j.val

def compute (src : Fin 336 → Source) : Bounds := fun i a =>
  CatalogNorm.aggregate (fun j => planes (cells (src i) j) a)

structure Layout (x : Image) (src : Fin 336 → Source) : Prop where
  shape : ∀ i, Shape x (locate i) (src i)
  pad : ∀ i j l, (src i).k ≤ l.val → ∀ a, planes (cells (src i) j) a l = 0
  unused : ∀ i j a, (src i).digits ≤ a.val → ∀ l, planes (cells (src i) j) a l = 0

theorem limit (layout : Layout x src) (i : Fin 336) : (src i).k ≤ 16384 := by
  rw [(layout.shape i).inner]
  unfold TileMap.k
  split <;> decide

theorem exactBounds (reg : Enrolled tape inv m x) (layout : Layout x src) :
    Exact x (compute src) := by
  have each (i : Fin 336) (a : Fin 8) :
      CatalogNorm.valid (src i).k (compute src i a) ∧
      (count x i ≤ a.val → compute src i a = blank) := by
    obtain ⟨len,w,_,_,_,fits,_⟩ := dimensions reg (layout.shape i)
    let _ : Nonempty (Live (src i)) := ⟨⟨⟨0,Nat.two_pow_pos _⟩,by simp; omega⟩⟩
    have checks := CatalogNorm.padded (cells (src i)) (by omega : 1 ≤ (src i).k)
      (limit layout i) fits (layout.pad i) (layout.unused i) a
    refine ⟨checks.1,fun late => checks.2.2 ?_⟩
    rw [(layout.shape i).planes]
    exact late
  exact ⟨fun i a => by rw [← (layout.shape i).inner]; exact (each i a).1,
    fun i a => (each i a).2⟩

theorem authenticated {bytes : List Bool} {data : List (Key × PlaneBounds.Norm)}
    (reg : Enrolled tape inv m x) (layout : Layout x src)
    (clean : ¬ AuthenticatedGraph.Alias tape)
    (enrolled : Pin tape pin (encode x m (norms (compute src)))) (observed : Pin tape pin bytes)
    (accepted : CatalogWire.decode x m bytes = some data) : select data = compute src := by
  obtain ⟨a,b⟩ := CatalogWire.checked clean enrolled (exactBounds reg layout) observed
  rw [Option.some.inj (accepted.symm.trans a)]
  exact b

theorem row {tile : Fin 336} {rows : List Reading} {raw bytes : List Bool}
    {data : List (Key × PlaneBounds.Norm)} {b : Fin 5} {g : Fin 32} {i : Fin (PositionOrder.width g)}
    (reg : Enrolled tape inv m x) (layout : Layout x src)
    (enrolled : Pin tape pin (encode x m (norms (compute src)))) (observed : Pin tape pin bytes)
    (accepted : CatalogWire.decode x m bytes = some data)
    (r : ReceiptLog.Received src route tape tile rows raw)
    (item : PositionOrder.Located (src tile) (anchors x tile) tape r.rs r.bs r.panels b g i)
    (fn : HashDependencies.Functional tape) (clean : ¬ AuthenticatedGraph.Alias tape)
    (keep : OrdinaryCalls.Keeps tape db) (sub : db ⊆ tape)
    (xs : List Word) (input : item.reading.input.val = JointFields.rowBits xs)
    (j : Row (table (src tile) rows)) (live : j.val < (src tile).rows)
    (w : Index (src tile).width → Word) (grid u : ℕ)
    (left : Represents w grid (weight (table (src tile) rows) j))
    (checked : FrozenDecoder.Test (src tile) item.reading j.val grid (select data tile) u) :
    CausalEvaluation.Receipt route (fromBytes src) tape db
      ⟨(src tile).width,w,PositionOrder.padded (src tile) xs⟩ u := by
  obtain ⟨_,_,_,_,_,fits,_⟩ := dimensions reg (layout.shape tile)
  rw [authenticated reg layout clean enrolled observed accepted] at checked
  refine PositionOrder.receipt r item fn clean keep sub xs input j live fits (limit layout tile)
    w grid u _ left (fun a => ?_) checked
  exact CatalogNorm.covers (fun r => planes (cells (src tile) r) a) ⟨j,live⟩

end
end CatalogRows
