import FixedModel
import GridReplay

/-! Enrollment messages before any prompts. The fixed source enters as
raw little-endian arrays, with one preimage per registered projection.
The inventory pin is distinct from the registry and catalog pins. -/
namespace ModelInputs
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (key log)
open QueryStream (Hash replay)
open JointInputs (History)
open TileMap (Role total k)
open WeightRows (Manifest grid)
open ModelImage (Enrolled Image)
open SessionInputs (Files Pins)
open EmbeddingPaths (Pin)
open OracleAddress HashDependencies
open TileInputs (Tile model)
open WireOctets (view)
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

structure Data where
  embedding : ByteArray
  projection : Role → ByteArray
  inventory : ByteArray
  norms : Fin 65 → Block

def weights (w : Data) : WeightRows.Files :=
  fun i => GridBytes.words (total i * k i) (w.projection i)

def row (a : Files) (i : Fin 65) :=
  let j := 144 + 8192*i.val
  a.registry.extract j (j+8192)

theorem rowView {a : Files} (h : a.registry.size = 569653) (i : Fin 65) :
    view (row a i) = List.ofFn (ModelImage.norm (model a h) i) := by
  let j := 144 + 8192*i.val
  have room : j+8192 ≤ a.registry.size := by unfold j; omega
  have len : (a.registry.extract j (j+8192)).size = 8192 := by
    rw [ByteArray.size_extract]; omega
  apply List.ext_getElem
  · rw [WireOctets.size,List.length_ofFn]
    change 8*(a.registry.extract j (j+8192)).size = 65536
    rw [len]
  · intro l left right
    rw [WireOctets.get left,List.getElem_ofFn]
    rw [List.length_ofFn] at right
    have within : l/8 < (a.registry.extract j (j+8192)).size := by omega
    change BitWindow.bit (a.registry.extract j (j+8192)) l =
      BitWindow.bit a.registry (8*j+l)
    rw [BitWindow.bit,BitWindow.bit,show (8*j+l)/8 = j+l/8 by omega,
      show (8*j+l)%8 = l%8 by omega]
    rw [Array.getElem?_eq_getElem (by exact within),Array.getElem?_eq_getElem
      (by change j+l/8 < a.registry.size; omega)]
    simp only [Option.getD_some,← ByteArray.getElem_eq_getElem_data,ByteArray.getElem_extract]

def tensors (a : Files) (x : Image) (w : Data) : Tape :=
  (w.embedding, BarrierChain.block (ModelImage.embeddingRaw x)) ::
    (List.ofFn (fun i => (row a i, w.norms i)) ++
      List.ofFn (fun i => (w.projection i, BarrierChain.block (ModelImage.raw x i))))

def ledger (a : Files) (p : Pins) (x : Image) (w : Data) (inv : Block) : Tape :=
  tensors a x w ++ [(w.inventory,inv),(a.registry,p.registry),(a.catalog,p.catalog)]

variable {a : Files} {p : Pins} {h : a.registry.size = 569653} {w : Data}
    {inv : Block} {db : History} {hash : Hash}

theorem count (x : Image) : (ledger a p x w inv).length = 294 := by
  simp only [ledger,tensors,List.length_cons,List.length_append,List.length_ofFn,List.length_nil]

theorem pinned {qs : Tape} {v : ByteArray} {y : Block}
    (answered : replay hash qs = true) (sub : log qs ⊆ db) (mem : (v,y) ∈ qs) :
    Pin db (digest y) (view v) := by
  refine ⟨key v,?_,ChallengeReplay.at_key ((QueryStream.played.mp answered _ mem).1)⟩
  exact sub (List.mem_map.mpr ⟨(v,y),mem,rfl⟩)

def roleOK (x : Image) (w : Data) (i : Role) : Bool :=
  let d := ModelImage.digits x i
  let g := grid x i
  decide ((w.projection i).size = 2*(total i*k i) ∧
    5 ≤ d ∧ d ≤ 8 ∧ g ≤ 260 ∧ d ≤ 1+(260-g)/7 ∧
    (ModelImage.exponent x i).val = ScannedRows.exponentBits g ∧
    GridBytes.scan (weights w i) = some (g,d))

/-- The expected norm digests are bound to the exact inventory string.
The only callback in this check is the 294-entry replay. -/
def check (hash : Hash) (a : Files) (p : Pins) (h : a.registry.size = 569653)
    (w : Data) (inv : Block) : Bool :=
  let x := model a h
  decide (w.embedding.size = 2*(128256*4096) ∧
    List.ofFn (ModelImage.read x 0 128 (by decide)) = ModelImage.header ∧
    (∀ i j, Bf16Grid.exponent (ModelImage.gamma x i j) ≠ 255) ∧
    (∀ i, roleOK x w i = true) ∧
    view w.inventory = ModelImage.manifest x (digest ∘ w.norms) ∧
    view a.catalog = CatalogWire.encode x (digest p.registry)
      (CatalogWire.norms (CatalogRows.compute (WeightBasis.sources x (weights w)))) ∧
    replay hash (ledger a p x w inv) = true)

theorem admitted
    (ok : check hash a p h w inv = true)
    (sub : log (ledger a p (model a h) w inv) ⊆ db) :
    let x := model a h
    Enrolled db (digest inv) (digest p.registry) x ∧ Manifest db x (weights w) ∧
    Pin db (ModelImage.embeddingRaw x) (view w.embedding) ∧
    Pin db (digest p.catalog) (CatalogWire.encode x (digest p.registry)
      (CatalogWire.norms (CatalogRows.compute (WeightBasis.sources x (weights w))))) := by
  intro x
  unfold check at ok
  obtain ⟨_,ver,finite,roles,layout,norms,answers⟩ := of_decide_eq_true ok
  have role (i : Role) := of_decide_eq_true (show roleOK x w i = true from roles i)
  have tail : ∀ t ∈ [(w.inventory,inv),(a.registry,p.registry),(a.catalog,p.catalog)],
      Pin db (digest t.2) (view t.1) := by
    rintro ⟨b,y⟩ mem
    exact pinned answers sub (List.mem_append_right _ mem)
  have front : ∀ t ∈ tensors a x w, Pin db (digest t.2) (view t.1) := by
    rintro ⟨b,y⟩ mem
    exact pinned answers sub (List.mem_append_left _ mem)
  have authenticated : Pin db (digest p.registry) (List.ofFn x) := by
    rw [RegistryReplay.bits h]
    exact tail (a.registry,p.registry) (.tail _ (.head _))
  have norm (i : Fin 65) :
      Pin db ((digest ∘ w.norms) i) (List.ofFn (ModelImage.norm x i)) := by
    rw [← rowView h]
    exact front (row a i,w.norms i) (.tail _ (List.mem_append_left _ (List.mem_ofFn.mpr ⟨i,rfl⟩)))
  have inventory : Pin db (digest inv) (ModelImage.manifest x (digest ∘ w.norms)) := by
    rw [← layout]
    exact tail (w.inventory,inv) (.head _)
  have embedding := front (w.embedding, BarrierChain.block (ModelImage.embeddingRaw x)) (.head _)
  change Pin db (digest (BarrierChain.block (ModelImage.embeddingRaw x))) (view w.embedding) at embedding
  rw [BarrierChain.decoded] at embedding
  refine ⟨⟨authenticated,ver,finite,?_,?_,digest ∘ w.norms,norm,inventory⟩,
    ⟨?_,?_,?_⟩,embedding,?_⟩
  · intro i
    exact ⟨(role i).2.1,(role i).2.2.1⟩
  · intro i
    obtain ⟨_,_,_,limit,width,exp,_⟩ := role i
    exact ⟨grid x i,limit,width,exp⟩
  · intro i
    rw [weights,GridBytes.words,List.length_ofFn]
  · intro i
    have recorded := front (w.projection i,BarrierChain.block (ModelImage.raw x i))
      (.tail _ (List.mem_append_right _ (List.mem_ofFn.mpr ⟨i,rfl⟩)))
    change Pin db (digest (BarrierChain.block (ModelImage.raw x i))) (view (w.projection i)) at recorded
    rw [BarrierChain.decoded,GridReplay.row (role i).1] at recorded
    exact recorded
  · intro i
    rw [← GridReplay.same]
    exact (role i).2.2.2.2.2.2
  · rw [← norms]
    exact tail (a.catalog,p.catalog) (.tail _ (.tail _ (.head _)))

open SessionInputs (Entries)
open SessionScan (Reports)
open ArchiveTape (Session)

def complete {ts : Fin 336 → Tile} (inv : Block)
    (rs : Reports a p (weights w) h db ts hash) :=
  ledger a p (model a h) w inv ++ SessionScan.ledger rs

theorem allowance {ts : Fin 336 → Tile} (rs : Reports a p (weights w) h db ts hash) :
    (complete (w := w) inv rs).length ≤ PublicReceiver.perSession := by
  rw [complete,List.length_append,count,Nat.add_comm]
  exact SessionScan.allowance rs (by decide)

open scoped Classical in
def run (hash : Hash) (a : Files) (p : Pins) (h : a.registry.size = 569653)
    (w : Data) (inv : Block) (db : History) (ts : Fin 336 → Tile) :
    Option (Entries × (Fin 5 → List ℕ) × Reports a p (weights w) h db ts hash) :=
  if ok : check hash a p h w inv = true then
    if seen : log (ledger a p (model a h) w inv) ⊆ db then
      if fn : Functional db then
        if clean : ¬ AuthenticatedGraph.Alias db then
          let auth := admitted ok seen
          SessionScan.run hash h auth.1 auth.2.1 fn clean ts
        else none
      else none
    else none
  else none

/-- Apply the fixed-source event directly to the combined reader.
No manifest, catalog recomputation pin or enrollment proof is an input. -/
theorem served (good : FixedModel.Correct (weights w) db)
    {ts : Fin 336 → Tile} {entries : Entries} {ids : Fin 5 → List ℕ}
    {rs : Reports a p (weights w) h db ts hash}
    (ok : run hash a p h w inv db ts = some (entries,ids,rs)) :
    let x := model a h
    let src := WeightBasis.sources x (weights w)
    Pin db (ModelImage.embeddingRaw x) (view w.embedding) ∧
    replay hash (complete (w := w) inv rs) = true ∧
    log (complete (w := w) inv rs) ⊆ db ∧
    (complete (w := w) inv rs).length ≤ PublicReceiver.perSession ∧
    ∃ s : Session src db, s.x = x ∧ s.files = weights w ∧ s.m = digest p.registry ∧
      s.pin = digest p.catalog ∧ s.bytes = view a.catalog ∧ s.data = entries ∧
      s.req = digest ∘ p.requests ∧ s.tokens = ids ∧
      s.raw = (fun i => view (ts i).body) ∧ s.panels = (fun i => (rs i).panels) ∧
      FixedModel.Faithful s := by
  intro x src
  unfold run at ok
  split at ok
  · rename_i valid
    split at ok
    · rename_i seen
      split at ok
      · split at ok
        · have auth := admitted valid seen
          obtain ⟨_,_,safe⟩ := good
          obtain ⟨answers,sub,_,session⟩ :=
            safe a p h (digest inv) auth.1 auth.2.1 hash ts entries ids rs ok auth.2.2.2
          have pre := (of_decide_eq_true valid).2.2.2.2.2.2
          refine ⟨auth.2.2.1,?_,?_,allowance (w := w) rs,session⟩
          · rw [complete,QueryStream.appended,pre,answers]
            rfl
          · exact (QueryReplay.split _ _).mpr ⟨seen,sub⟩
        · cases ok
      · cases ok
    · cases ok
  · cases ok

end
end ModelInputs
