import PanelSeal
import ReceiptHash
import SessionScan

/-! No caller-supplied event tapes. Keep the four barrier digests
and three symbol digests subject to the original receiver checks. -/
namespace SessionHash
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (log)
open QueryStream (Hash replay)
open JointInputs (History)
open HashDependencies (Digest)
open SessionInputs (Files Pins Entries)
open EmbeddingPaths (Pin)
open OracleAddress HashDependencies
open TileInputs (Tile model)
open WireOctets (view)
open SessionScan (Reports ledger)
open FrozenDecoder (table)
open OrderedCohorts (batches)
noncomputable section
set_option maxHeartbeats 1650000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

structure Offer where
  worker : Fin 4
  parts : List PanelInputs.Packet
  body : ByteArray
  states : FoldBody.States
  salt : ℕ → Block

variable {a : Files} {p : Pins} {h : a.registry.size = 569653} {files : WeightRows.Files}
    {db : History} {inv : Digest} {ts : Fin 336 → Tile} {hash : Hash}
    {i : Fin 336} {o : Offer} {t : Tile}

def descriptor (hash : Hash) (a : Files) (p : Pins) (h : a.registry.size = 569653)
    (i : Fin 336) :=
  let make := RegistryStream.tile a.registry h i p.registry p.catalog p.requests
  make (hash (PanelStream.descriptor (make p.registry)))

def shape (a : Files) (h : a.registry.size = 569653) (i : Fin 336) :=
  RegistryStream.columns (RegistryStream.rows i) (RegistryStream.low i)
    (RegistryStream.high i) (ModelImage.digits (model a h) (TileMap.locate i).role)

def generate (hash : Hash) (a : Files) (p : Pins) (h : a.registry.size = 569653)
    (files : WeightRows.Files) (i : Fin 336) (o : Offer) : Option Tile := do
  let src := WeightBasis.sources (model a h) files i
  let d := descriptor hash a p h i
  let ps := PanelInputs.panels hash d 0 o.parts
  let (_,pre) ← PanelSeal.endState hash d ps
  let rows := (batches o.worker src d ps).flatten
  let (_,_,l) ← ReceiptHash.build hash (table src rows) (shape a h i) o.states
    (2^64-331) pre o.body
  return ⟨o.worker,o.parts,o.body,l,o.salt⟩

def Bound (hash : Hash) (a : Files) (p : Pins) (h : a.registry.size = 569653)
    (files : WeightRows.Files) (i : Fin 336) (o : Offer) (t : Tile) :=
  let src := WeightBasis.sources (model a h) files i
  let d := descriptor hash a p h i
  let ps := PanelInputs.panels hash d 0 o.parts
  let before := PanelInputs.header hash d ps
  let rows := (batches o.worker src d ps).flatten
  t.worker = o.worker ∧ t.parts = o.parts ∧ t.body = o.body ∧ t.salt = o.salt ∧
  before.length = 331 ∧ (before++t.calls).length ≤ 2^64 ∧ replay hash t.calls = true ∧
  ∃ rs pre last n, PanelStream.check d ps (before++t.calls) = some (rs,pre,t.calls) ∧
    ReceiptHash.Matches (table src rows) (shape a h i) o.states pre o.body last n t.calls

theorem generated (ok : generate hash a p h files i o = some t) :
    Bound hash a p h files i o t := by
  simp only [generate,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨rs,pre⟩,front,⟨last,n,l⟩,end_,eq⟩ := ok
  cases eq
  obtain ⟨len,read⟩ := PanelSeal.started front l
  obtain ⟨cap,_,_,seen,shape_⟩ := ReceiptHash.consumed end_
  dsimp only [Bound]
  exact ⟨rfl,rfl,rfl,rfl,len,by rw [List.length_append,len]; omega,
    seen,_,_,_,_,read,shape_⟩

abbrev Sealed (a : Files) (p : Pins) (files : WeightRows.Files)
    (h : a.registry.size = 569653) (db : History) (hash : Hash) :=
  Σ ts : Fin 336 → Tile, Entries × (Fin 5 → List ℕ) × Reports a p files h db ts hash

def run (hash : Hash) (size : a.registry.size = 569653)
    (registered : ModelImage.Enrolled db inv (digest p.registry) (model a size))
    (manifest : WeightRows.Manifest db (model a size) files)
    (fn : Functional db) (clean : ¬ AuthenticatedGraph.Alias db)
    (offers : Fin 336 → Offer) : Option (Sealed a p files size db hash) := do
  let ts ← SessionScan.collect (fun i => generate hash a p size files i (offers i))
  let result ← SessionScan.run hash size registered manifest fn clean ts
  return ⟨ts,result⟩

variable {reg : ModelImage.Enrolled db inv (digest p.registry) (model a h)}
    {file : WeightRows.Manifest db (model a h) files}
    {fn : Functional db} {clean : ¬ AuthenticatedGraph.Alias db}
    {rs : Reports a p files h db ts hash} {entries : Entries} {ids : Fin 5 → List ℕ}
    {offers : Fin 336 → Offer}

theorem received
    (ok : run hash h reg file fn clean offers = some ⟨ts,entries,ids,rs⟩) :
    let x := model a h
    let src := WeightBasis.sources x files
    Pin db (digest p.catalog) (CatalogWire.encode x (digest p.registry)
      (CatalogWire.norms (CatalogRows.compute src))) →
    (∀ i, Bound hash a p h files i (offers i) (ts i)) ∧
    (∀ i, TileInputs.check hash h reg file fn clean i (ts i) = some (rs i)) ∧
    replay hash (ledger rs) = true ∧ log (ledger rs) ⊆ db ∧
    (ledger rs).length ≤ PublicReceiver.perSession ∧
    ∃ s : ArchiveTape.Session src db, s.x = x ∧ s.m = digest p.registry ∧
      s.pin = digest p.catalog ∧ s.bytes = view a.catalog ∧ s.data = entries ∧
      s.req = digest ∘ p.requests ∧ s.tokens = ids ∧
      s.raw = (fun i => view (offers i).body) ∧ s.panels = fun i => (rs i).panels := by
  simp only [run,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨us,all_,result,checked,eq⟩ := ok
  cases eq
  intro x src pin
  have built := fun i => generated (SessionScan.collected all_ i)
  obtain ⟨each,seen,sub,limit,w,hx,hm,hp,hb,he,hr,ht,raw,panels⟩ :=
    SessionScan.received checked pin
  refine ⟨built,each,seen,sub,limit,w,hx,hm,hp,hb,he,hr,ht,?_,panels⟩
  rw [raw]
  exact funext fun i => congrArg view (built i).2.2.1

end
end SessionHash
