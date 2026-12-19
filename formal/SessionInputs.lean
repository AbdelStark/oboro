import ReceiptStream

/-! Recover the caller tokens and catalog from seven pinned strings of
bytes. One set of request, model and norm pins serves the whole session. -/
namespace SessionInputs
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (key log)
open JointInputs (History)
open HashDependencies (Digest)
open WireOctets (view)
open EmbeddingPaths (Pin)
open ModelImage (Image route)
open FrozenDecoder (Reading)
open ReceiptLog (Received)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def bit (b : ByteArray) (i : ℕ) :=
  if h : i / 8 < b.size then b[i / 8].toNat.testBit (i % 8) else false

theorem atBit (b : ByteArray) (i : ℕ) (fits : i < 8*b.size) :
    bit b i = BitWindow.bit b i := by
  have room : i/8 < b.size := by omega
  rw [bit,dite_eq_left room,BitWindow.bit,Array.getElem?_eq_getElem room]
  rfl

def octets (b : ByteArray) := List.ofFn fun i : Fin (8*b.size) => bit b i.val

theorem seen (b : ByteArray) : octets b = view b :=
  congrArg List.ofFn (funext fun i => atBit _ _ i.isLt)

def image (b : ByteArray) (_ : b.size = 569653) : Image := fun i => bit b i.val

theorem model (b : ByteArray) (size : b.size = 569653) :
    image b size = RegistryReplay.image b size :=
  funext fun i => atBit _ _ (by rw [size]; exact i.isLt)

structure Files where
  registry : ByteArray
  catalog : ByteArray
  requests : Fin 5 → ByteArray

structure Pins where
  registry : Block
  catalog : Block
  requests : Fin 5 → Block

def calls (a : Files) (p : Pins) : Tape :=
  (a.registry,p.registry) :: (a.catalog,p.catalog) ::
    List.ofFn fun i => (a.requests i,p.requests i)

theorem count (a : Files) (p : Pins) : (calls a p).length = 7 := by
  rw [calls,List.length_cons,List.length_cons,List.length_ofFn]

def tokens (b : ByteArray) := RequestBindings.decode (octets b)

def requests (bs : Fin 5 → ByteArray) : Option (Fin 5 → List ℕ) := do
  let xs ← (List.ofFn bs).mapM tokens
  if h : xs.length = 5 then
    some fun i => xs[i.val]'(h.symm ▸ i.isLt)
  else none

abbrev Entries := List (CatalogWire.Key × PlaneBounds.Norm)

def check (hash : QueryStream.Hash) (a : Files) (p : Pins) :
    Option (Entries × (Fin 5 → List ℕ)) := do
  if h : a.registry.size = 569653 then
    if a.catalog.size ≤ 80+9*336*8 ∧
        (List.ofFn a.requests).all (fun b => b.size == 4112) = true ∧
        QueryStream.replay hash (calls a p) = true then
      let entries ← CatalogWire.decode (image a.registry h) (digest p.registry) (octets a.catalog)
      let ids ← requests a.requests
      return (entries,ids)
    else none
  else none

theorem each {bs : List ByteArray} {ids : List (List ℕ)} (ok : bs.mapM tokens = some ids) :
    bs.map tokens = ids.map some := by
  induction bs generalizing ids with
  | nil => cases ok; rfl
  | cons b bs ih =>
    rw [List.mapM_cons] at ok
    simp only [bind,Option.bind_eq_some_iff] at ok
    obtain ⟨v,h,us,rest,eq⟩ := ok
    cases eq
    rw [List.map_cons,h,ih rest]
    rfl

theorem decoded {bs : Fin 5 → ByteArray} {ids : Fin 5 → List ℕ}
    (ok : requests bs = some ids) (i : Fin 5) :
    RequestBindings.decode (view (bs i)) = some (ids i) := by
  simp only [requests,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨vs,h,ok⟩ := ok
  split at ok
  · rename_i len
    cases ok
    have eq := each h
    have sub := congrArg (fun l : List (Option (List ℕ)) => l[i.val]?) eq
    simp only [List.getElem?_map,List.getElem?_ofFn,Option.map_some,
      List.getElem?_eq_getElem (by rw [len]; exact i.isLt),i.isLt,↓reduceDIte,tokens,seen] at sub
    exact Option.some.inj sub
  · cases ok

variable {a : Files} {p : Pins} {hash : QueryStream.Hash} {db : History}
    {entries : Entries} {ids : Fin 5 → List ℕ}

theorem pinned {b : ByteArray} {h : Block}
    (hashes : QueryStream.replay hash (calls a p) = true) (sub : log (calls a p) ⊆ db)
    (mem : (b,h) ∈ calls a p) : Pin db (digest h) (view b) := by
  refine ⟨key b,?_,ChallengeReplay.at_key ((QueryStream.played.mp hashes _ mem).1)⟩
  exact sub (List.mem_map.mpr ⟨(b,h),mem,rfl⟩)

theorem checked (ok : check hash a p = some (entries,ids)) (sub : log (calls a p) ⊆ db) :
    ∃ size : a.registry.size = 569653,
      QueryStream.replay hash (calls a p) = true ∧
      Pin db (digest p.registry) (view a.registry) ∧ Pin db (digest p.catalog) (view a.catalog) ∧
      CatalogWire.decode (RegistryReplay.image a.registry size) (digest p.registry)
        (view a.catalog) = some entries ∧
      ∀ i, Pin db (digest (p.requests i)) (view (a.requests i)) ∧
        RequestBindings.decode (view (a.requests i)) = some (ids i) := by
  unfold check at ok
  split at ok
  next size =>
    split at ok
    next valid =>
      simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq,
        Prod.mk.injEq] at ok
      obtain ⟨us,h,vs,r,rfl,rfl⟩ := ok
      rw [model,seen] at h
      have hashes := valid.2.2
      refine ⟨size,hashes,pinned hashes sub (.head _),pinned hashes sub (.tail _ (.head _)),h,?_⟩
      intro i
      exact ⟨pinned hashes sub (.tail _ (.tail _ (List.mem_ofFn.mpr ⟨i,rfl⟩))),decoded r i⟩
    next => cases ok
  next => cases ok

/-- Assemble the 336 outputs of the receipt reader with a single set of caller pins. -/
theorem session {files : WeightRows.Files} {inv : Digest}
    (size : a.registry.size = 569653)
    (ok : check hash a p = some (entries,ids)) (sub : log (calls a p) ⊆ db)
    (payloads : Fin 336 → ByteArray) (panels : Fin 336 → List Reading) :
    let x := RegistryReplay.image a.registry size
    let src := WeightBasis.sources x files
    ModelImage.Enrolled db inv (digest p.registry) x →
    WeightRows.Manifest db x files →
    Pin db (digest p.catalog) (CatalogWire.encode x (digest p.registry)
      (CatalogWire.norms (CatalogRows.compute src))) →
    (∀ i, ∃ r : Received src route db i (panels i) (view (payloads i)),
      Nonempty (PanelArchive.Read x (digest p.registry) (digest p.catalog) (digest ∘ p.requests) r)) →
    ∃ s : ArchiveTape.Session src db, s.x = x ∧ s.m = digest p.registry ∧
      s.pin = digest p.catalog ∧ s.bytes = view a.catalog ∧ s.data = entries ∧
      s.req = digest ∘ p.requests ∧ s.tokens = ids ∧ s.raw = view ∘ payloads ∧
      s.panels = panels := by
  intro x src enrolled manifest norms tiles
  obtain ⟨_,_,_,observed,valid,caller⟩ := checked ok sub
  have pair (i) : Nonempty (Σ r : Received src route db i (panels i) (view (payloads i)),
      PanelArchive.Read x (digest p.registry) (digest p.catalog) (digest ∘ p.requests) r) := by
    obtain ⟨r,⟨read⟩⟩ := tiles i
    exact ⟨⟨r,read⟩⟩
  let chosen := fun i => Classical.choice (pair i)
  let s := PanelArchive.assemble (panels := panels) (bodies := view ∘ payloads)
    (ids := ids) (req := digest ∘ p.requests)
    enrolled manifest (WeightBasis.placed x files) norms observed valid
    (fun i => ⟨view (a.requests i),caller i⟩)
    (fun i => (chosen i).1) (fun i => (chosen i).2)
  exact ⟨s,rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩

end
end SessionInputs
