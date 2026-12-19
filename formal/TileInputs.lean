import SessionInputs

/-! Consume an observed public tile against the same registry, worker split,
hash and history throughout. The returned record retains the concrete logs. -/
namespace TileInputs
open OracleAddress HashDependencies
open JointInputs (History)
open M31Tower (E16)
open FrozenDecoder (Source Reading table)
open TableShape (Assignment geometry)
open CausalEvaluation (Coordinates)
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ReceiverPosition (Record)
open ReceiptLog (report Received)
open ModelImage (anchors route)
open TileMap (locate)
open DrawStream (Draws trace)
open SuffixReplay (Linked)
open WireOctets (view)
open OrderedCohorts (batches)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

open ChallengeReplay (log)
open HashDependencies (Digest)
open SessionInputs (Files Pins)
open ReceiptStream (transcriptLimit)

structure Tile where
  worker : Fin 4
  parts : List PanelInputs.Packet
  body : ByteArray
  calls : Tape
  salt : ℕ → Block

variable {a : Files} {p : Pins} {files : WeightRows.Files} {inv : Digest}
    {db : History} {i : Fin 336}

abbrev model (a : Files) (size : a.registry.size = 569653) :=
  RegistryReplay.image a.registry size

structure Valid (a : Files) (p : Pins) (files : WeightRows.Files)
    (size : a.registry.size = 569653) (db : History) (i : Fin 336) (tile : Tile)
    (hash : QueryStream.Hash) (panels : List Reading)
    (registration rows events paths barriers : Tape) : Prop where
  fixed : registration.length = 1048575 ∧ rows.length = 5596 ∧ barriers.length = 7
  limit : events.length ≤ transcriptLimit ∧ paths.length ≤ 69000
  logged : log (rows ++ events ++ paths ++ barriers) ⊆ db
  enrolled : log registration ⊆ db
  base : QueryStream.replay hash registration = true
  replay : QueryStream.replay hash (rows ++ events ++ paths ++ barriers) = true
  read : ∃ r : Received (WeightBasis.sources (model a size) files) route db i panels (view tile.body),
    Nonempty (PanelArchive.Read (model a size) (digest p.registry) (digest p.catalog)
      (digest ∘ p.requests) r)

structure Result (a : Files) (p : Pins) (files : WeightRows.Files)
    (size : a.registry.size = 569653) (db : History) (i : Fin 336) (tile : Tile)
    (hash : QueryStream.Hash) where
  panels : List Reading
  registration : Tape
  rows : Tape
  events : Tape
  paths : Tape
  barriers : Tape
  valid : Valid a p files size db i tile hash panels registration rows events paths barriers

def Result.tape {size : a.registry.size = 569653} {tile : Tile} {hash : QueryStream.Hash}
    (r : Result a p files size db i tile hash) :=
  r.registration ++ (r.rows ++ r.events ++ r.paths ++ r.barriers)

theorem bounded {size : a.registry.size = 569653} {tile : Tile} {hash : QueryStream.Hash}
    (r : Result a p files size db i tile hash) :
    r.tape.length ≤ transcriptLimit + ReceiptCount.outside := by
  obtain ⟨registration,rows,barriers⟩ := r.valid.fixed
  obtain ⟨events,paths⟩ := r.valid.limit
  simp only [Result.tape,List.length_append,ReceiptCount.outside]
  omega

open RootStream (level fold call build leaves)
open QueryStream (Hash replay played appended)

theorem parents (hash : Hash) (xs : List Block) : replay hash (level hash xs) = true := by
  match xs with
  | [] => rfl
  | [_] => rfl
  | a::b::t =>
    rw [RootStream.paired,played]
    intro e mem
    rcases List.mem_cons.mp mem with rfl | m
    · refine ⟨?_,rfl⟩
      simp only [call,PathStream.parent,ByteArray.size_append,FieldStream.put_size,
        a.property,b.property]
      decide
    · exact played.mp (parents hash t) _ m
termination_by xs.length

theorem upper (hash : Hash) (n : ℕ) (xs : List Block) :
    replay hash (fold hash n xs).2 = true := by
  induction n generalizing xs with
  | zero => rfl
  | succ n ih =>
    rw [RootStream.fold]
    exact (appended _ _).trans (by rw [parents,ih]; rfl)

theorem baseCalls {h : ℕ} (depth : h ≤ 18) (cols : BaseColumns.Shape h) (src : ℕ)
    (salt : ℕ → Block) (v : ℕ → cols.Physical → M31Tower.F) (hash : Hash) (n : ℕ) :
    replay hash (build hash n (RootReplay.message cols src salt v)).2 = true := by
  unfold build
  rw [appended,upper,Bool.and_true,played]
  intro e mem
  obtain ⟨j,_,rfl⟩ := List.mem_map.mp mem
  refine ⟨?_,rfl⟩
  let s := CellReplay.layout cols
  have small : s.rows ≤ 8 * 2^18 :=
    Nat.mul_le_mul cols.depth (Nat.pow_le_pow_right (by decide) depth)
  have size : (CellStream.body (RootStream.full s) (RootReplay.values (v j)) 0).size = s.rows * 4 := by
    simp [CellStream.body,ByteArray.size,CellStream.Shape.rows,RootStream.full]
  have tag : "OBORO-VZP1".toUTF8.size = 10 := by decide +kernel
  simp only [call,RootReplay.message,RootStream.input,CellStream.leaf,
    ByteArray.size_append,tag,FieldStream.put_size,(salt j).property]
  change 10+4+4+8+64+38 + (CellStream.body (RootStream.full s) (RootReplay.values (v j)) 0).size < 2^64
  omega

/-- Retain the successful decision for the next dependent check. -/
def require (P : Prop) [Decidable P] : Option (PLift P) :=
  if ok : P then some ⟨ok⟩ else none

open scoped Classical in
def check (hash : QueryStream.Hash) (size : a.registry.size = 569653)
    (registered : ModelImage.Enrolled db inv (digest p.registry) (model a size))
    (manifest : WeightRows.Manifest db (model a size) files)
    (fn : Functional db) (clean : ¬ AuthenticatedGraph.Alias db)
    (i : Fin 336) (tile : Tile) :
    Option (Result a p files size db i tile hash) := do
  let src := WeightBasis.sources (model a size) files
  let descriptor := RegistryStream.tile a.registry size i p.registry p.catalog p.requests
  let d := descriptor (hash (PanelStream.descriptor (descriptor p.registry)))
  let ps := PanelInputs.panels hash d 0 tile.parts
  let events := PanelInputs.header hash d ps ++ tile.calls
  let rows := PanelStream.inputs d ps
  let ⟨frames,parsed⟩ ← (VisitReplay.run (src i) ps).attach
  let ⟨(entries,pre,tail),start⟩ ← (PanelStream.check d ps events).attach
  let ⟨eq⟩ ← require (tail = tile.calls)
  let ⟨room⟩ ← require (PanelInputs.room (rows ++ PanelInputs.header hash d ps) = true)
  let ⟨played⟩ ← require (QueryStream.replay hash tile.calls = true)
  let panels := (batches tile.worker (src i) d ps).flatten
  let ⟨(vs,_,_,_,b,last,m,remaining),loaded⟩ ←
    (ProductTable.load (table (src i) panels) tile.body pre tile.calls).attach
  let columns := RegistryReplay.columns registered ((WeightBasis.placed (model a size) files).shape i) b
  let k := (src i).low+(src i).high+13
  let tag := anchors (model a size) i
  let ⟨(sa,sb,sc,root,ds,_,_,paths),later⟩ ←
    (FoldInputs.check hash last m remaining k (CellReplay.layout columns) tag.src d.root tile.body).attach
  let used := QueryStream.history rows events paths
  let ⟨seen⟩ ← require (log used ⊆ db)
  let fixed := start.trans (congrArg (fun l : Tape => some (entries,pre,l)) eq)
  let received := ReceiptStream.receive (tile := i) (raw := a.registry)
    (registry := p.registry) (pin := p.catalog) (req := p.requests) (parts := tile.parts)
    (hash := hash) (body := tile.body) size tile.worker registered manifest parsed fixed room
    played b vs loaded later seen
  let w := trace ds.a paths.a.path
  let j := trace ds.b paths.b.path
  let e := trace ds.c paths.c.path
  let f := trace ds.d paths.d.path
  let ⟨(payload,bits),front⟩ ← (OpeningWire.decode k (view tile.body)).attach
  let ⟨v,back⟩ ← ((SuffixReplay.code columns w j e f).read bits).attach
  let ⟨(t,out),built⟩ ← (ScheduleRemap.collect ScheduleTable.empty
    (ReceiverSchedules.workers (src i) (batches tile.worker (src i) d ps))).attach
  let x : Assignment (geometry b.lo b.hi b.pos) 5114 :=
    MixInputs.assignment (b.lo++b.hi).length 5114 vs
  let ⟨arithmetic⟩ ← require ((ProductLoop.check payload b.z ((b.lo++b.hi)++b.pos)
    (OrderedCohorts.middle b x tile.worker frames)
    (ReceiverTerminal.factor b x t out frames.flatten)).isSome = true)
  let base := RootReplay.registration hash tag.src tile.salt b columns
  let ⟨right⟩ ← require (base.1 = [d.root])
  let ⟨issued⟩ ← require (log base.2 ⊆ db)
  let full := (RootReplay.coverage b columns right issued).2
  let link : Linked db tag.src d.root columns w j e f v := by
    obtain ⟨r,l,z,fr,bk,_,_,_,link,_⟩ := received.2.2
    cases Option.some.inj (front.symm.trans fr)
    cases Option.some.inj (back.symm.trans bk)
    exact link
  let prior := (log tile.calls).take (m-330)
  let ⟨extra,done⟩ ← (BarrierChain.run hash tag.first
    (WeightBasis.registered registered manifest b full fn clean)
    prior payload.endValue (digest last) m link sa sb sc root).attach
  let ⟨lastSeen⟩ ← require (log extra ⊆ db)
  return ⟨panels,base.2,rows,events,paths.calls,extra,by
    obtain ⟨bound,_,r,l,z,fr,bk,y,o,join,link',close⟩ := received
    cases Option.some.inj (front.symm.trans fr)
    cases Option.some.inj (back.symm.trans bk)
    cases Option.some.inj (built.symm.trans join)
    obtain ⟨_,time,count,tree,finish⟩ := close arithmetic tile.salt right issued
    obtain ⟨limits,rcpt,read,_⟩ := finish extra lastSeen (fun _ _ => done)
    obtain ⟨length,sub,replay,_⟩ := limits fn clean
    have depth : b.hi.length ≤ 18 := by
      rw [(RegistryReplay.lengths b).2,((WeightBasis.placed (model a size) files).shape i).top]
      unfold TileMap.high TileMap.rowBits
      split_ifs <;> omega
    exact ⟨⟨tree,count,length⟩,⟨time,bound⟩,sub,issued,
      baseCalls depth columns tag.src tile.salt (WeightBasis.symbols b columns) hash _,
      replay,rcpt,read⟩⟩


theorem matched {size : a.registry.size = 569653} {tile : Tile} {hash : Hash}
    (r : Result a p files size db i tile hash) :
    replay hash r.tape = true ∧ log r.tape ⊆ db := by
  refine ⟨?_,(QueryReplay.split _ _).mpr ⟨r.valid.enrolled,r.valid.logged⟩⟩
  rw [Result.tape,appended,r.valid.base,r.valid.replay]
  rfl

theorem accepted {size : a.registry.size = 569653} {tile : Tile} {hash : Hash}
    {reg : ModelImage.Enrolled db inv (digest p.registry) (model a size)}
    {file : WeightRows.Manifest db (model a size) files}
    {fn : Functional db} {clean : ¬ AuthenticatedGraph.Alias db}
    (ok : (check hash size reg file fn clean i tile).isSome = true) :
    ∃ (calls : Tape) (panels : List Reading),
    replay hash calls = true ∧ log calls ⊆ db ∧
    calls.length ≤ transcriptLimit + ReceiptCount.outside ∧
    ∃ receipt : Received (WeightBasis.sources (model a size) files) route db i panels (view tile.body),
      Nonempty (PanelArchive.Read (model a size) (digest p.registry) (digest p.catalog)
        (digest ∘ p.requests) receipt) :=
  let r := (check hash size reg file fn clean i tile).get ok
  ⟨r.tape,r.panels,(matched r).1,(matched r).2,bounded r,r.valid.read⟩

end
end TileInputs
