import BarrierChain
import ReceiverProduct
import PanelArchive
import VisitReplay
import OrderedCohorts
import RootReplay
import ReceiptCount
import ProductLoop
import ProductTable
import FoldInputs
import PanelInputs

/-! The archived public receipt and the ordered hash scans use one enrolled
tile and one opening. The panel digests and 330 framed messages are built from
the registered descriptor, caller pins, row data and claim bytes. The
field samples supply the assignment, point and round coordinates.
The product check runs from the decoded coefficients. The remaining records
supply the three fold steps and final root. The hash callback builds the complete
registration tree and the query paths, and checks panel and transcript
records. Each accepted transcript accounts for every field retry and the
initial record independently of functional or collision hypotheses.
The receiver takes the enrolled registry bytes and constructs
the padded model from the registered files, the tile descriptor,
compact column layout, ordered worker chunks,
global position products, remapped IDs and query schedule. -/
namespace ReceiptStream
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

abbrev transcriptLimit : ℕ := 2^64

theorem receive {files : WeightRows.Files} {inv : Digest}
    {raw : ByteArray} (size : raw.size = 569653)
    {registry pin : Block} {req : Fin 5 → Block}
    {tile : Fin 336} {tape : History} {entries : List PrefixStream.Request} {pre : Block}
    {parts : List PanelInputs.Packet} {frames : List (List Record)} (worker : Fin 4)
    {body : ByteArray} {ds : Draws} {hash : QueryStream.Hash} {p : QueryStream.Paths hash}
    {calls rest remaining : Tape} {c last stop : Block} {s m endSeq : ℕ}
    {sa sb sc : FoldStream.Step} {root : Block}
    (enrolled : ModelImage.Enrolled tape inv (digest registry) (RegistryReplay.image raw size))
    (file : WeightRows.Manifest tape (RegistryReplay.image raw size) files) :
    let image := RegistryReplay.image raw size
    let src := WeightBasis.sources image files
    let placed := (WeightBasis.placed image files).shape tile
    let answer := hash (PanelStream.descriptor (RegistryStream.tile raw size tile registry pin req registry))
    let d := RegistryStream.tile raw size tile registry pin req answer
    let ps := PanelInputs.panels hash d 0 parts
    let first := PanelInputs.header hash d ps
    let all := first ++ calls
    VisitReplay.run (src tile) ps = some frames →
    PanelStream.check d ps all = some (entries,pre,calls) →
    PanelInputs.room (PanelStream.inputs d ps ++ first) = true →
    QueryStream.replay hash calls = true →
    ∀ (b : Coordinates (table (src tile) (batches worker (src tile) d ps).flatten))
      (vs : List E16),
    let columns := RegistryReplay.columns enrolled placed b
    ProductTable.load (table (src tile) (batches worker (src tile) d ps).flatten)
      body pre calls = some (vs,c,s,rest,b,last,m,remaining) →
    let x : Assignment (geometry b.lo b.hi b.pos) 5114 :=
      MixInputs.assignment (b.lo++b.hi).length 5114 vs
    FoldInputs.check hash last m remaining ((src tile).low+(src tile).high+13)
      (CellReplay.layout columns) (anchors image tile).src d.root body =
      some (sa,sb,sc,root,ds,stop,endSeq,p) →
    let used := QueryStream.history (PanelStream.inputs d ps) all p
    ChallengeReplay.log used ⊆ tape →
    let a := trace ds.a p.a.path
    let j := trace ds.b p.b.path
    let e := trace ds.c p.c.path
    let f := trace ds.d p.d.path
    let prior := (ChallengeReplay.log calls).take (m-330)
    p.calls.length ≤ 69000 ∧ QueryStream.replay hash used = true ∧
    ∃ payload tail v,
      OpeningWire.decode ((src tile).low+(src tile).high+13) (view body) = some (payload,tail) ∧
      (SuffixReplay.code columns a j e f).read tail = some v ∧
      ∃ (t : ScheduleTable.Table) (out : ReceiverTerminal.Maps),
      ScheduleRemap.collect ScheduleTable.empty (ReceiverSchedules.workers (src tile)
        (batches worker (src tile) d ps)) = some (t,out) ∧
      ∃ link : Linked tape (anchors image tile).src d.root columns a j e f v,
        (ProductLoop.check payload b.z ((b.lo++b.hi)++b.pos)
          (OrderedCohorts.middle b x worker frames)
          (ReceiverTerminal.factor b x t out frames.flatten)).isSome = true →
        ∀ salt : ℕ → Block,
        let registration := RootReplay.registration hash (anchors image tile).src salt b columns
        ∀ (rootOk : registration.1 = [d.root]) (seen : ChallengeReplay.log registration.2 ⊆ tape),
        let full := (RootReplay.coverage b columns rootOk seen).2
        all.length = endSeq + 1 ∧ all.length ≤ transcriptLimit ∧
        (PanelStream.inputs d ps).length = 5596 ∧ registration.2.length = 1048575 ∧
        ∀ extra : Tape, ChallengeReplay.log extra ⊆ tape →
        (∀ (fn : Functional tape) (clean : ¬ AuthenticatedGraph.Alias tape),
          BarrierChain.run hash (anchors image tile).first
            (WeightBasis.registered enrolled file b full fn clean)
            prior payload.endValue (digest last) m link sa sb sc root = some extra) →
        (Functional tape → ¬ AuthenticatedGraph.Alias tape →
          extra.length = 7 ∧ ChallengeReplay.log (used ++ extra) ⊆ tape ∧
          QueryStream.replay hash (used ++ extra) = true ∧
          (used ++ extra).length ≤ transcriptLimit + 74603 ∧
          (registration.2 ++ used ++ extra).length ≤ transcriptLimit + ReceiptCount.outside) ∧
        ∃ receipt : Received src route tape tile (batches worker (src tile) d ps).flatten (view body),
          Nonempty (PanelArchive.Read image (digest registry) (digest pin) (digest ∘ req) receipt) ∧
          receipt.panels = PanelDirectory.groups (src tile) (ps.map (PanelMessages.bytes d)) ∧
          report receipt.prefixBytes = b.report prior payload.endValue (digest last) m ∧
          view body = OpeningWire.encode payload ((SuffixReplay.code columns a j e f).encode v) ∧
          ∀ db : History, Functional tape → ¬ AuthenticatedGraph.Alias tape →
            OrdinaryCalls.Keeps tape db → db ⊆ tape →
              CausalEvaluation.VerifiedTile route (FrozenDecoder.fromBytes src)
                tape db (table (src tile) (batches worker (src tile) d ps).flatten) := by
  intro image src placed answer d ps first all parsed start fits following b vs columns loaded x later
    used mem a j e f prior
  have replay := PanelInputs.generated (hash := hash) (d := d) (parts := parts) rfl fits following
  obtain ⟨scan,coordinates⟩ := ProductTable.received loaded
  have mixed := MixInputs.assigned scan
  obtain ⟨registered,place,offset,replies⟩ :=
    RegistryReplay.matched size tile registry pin req answer
  have shape := RegistryReplay.same size placed registry pin req answer
  obtain ⟨height,width,lower,cap,_⟩ := ModelImage.dimensions enrolled placed
  have limit := RegistryReplay.upper placed
  have source : 1 ≤ (src tile).digits ∧ (src tile).digits ≤ 8 := ⟨le_trans (by decide : 1 ≤ 5) lower,cap⟩
  have room := RegistryReplay.room placed b
  have ok := FoldInputs.checked later
  obtain ⟨_,draw⟩ := QueryStream.joined ok
  obtain ⟨draws,fold,read⟩ := DrawStream.joined draw
  obtain ⟨sizes,valid,seen,within,hp,hq,hr,hs⟩ := QueryReplay.recorded ds replay mem
  refine ⟨QueryReplay.bound read,QueryStream.generated p replay,?_⟩
  obtain ⟨payload,tail,v,front,back,link⟩ := SuffixReplay.checked columns hp hq hr hs read
  have reads := GridReplay.directory d tape ⟨by omega,limit⟩ source.2 (VisitReplay.frames parsed)
    (PanelStream.checked start).2.2.2
  have session := PanelDirectory.session shape height width valid start sizes seen reads
  have count : frames.flatten.length = 5115 := session.paired.length_eq.trans session.count
  have jobs := (OrderedCohorts.join worker
    (PanelDirectory.groups (src tile) (ps.map (PanelMessages.bytes d)))).symm
  obtain ⟨t,out,built,_,_⟩ := ReceiverSchedules.loadAll session source jobs
  refine ⟨payload,tail,v,front,back,t,out,built,link,?_⟩
  intro arithmetic salt registration rootOk issued full
  have product := coordinates payload tail front
  obtain ⟨middle,_,equal⟩ := (ProductLoop.checked _ _ _ _ _).mp arithmetic
  have inputs := ReceiptCount.panels valid start
  have clock : all.length = endSeq + 1 ∧ all.length ≤ transcriptLimit :=
    StreamCount.consumed inputs.1 mixed product draws
  have baseSize : registration.2.length = 1048575 := (RootReplay.coverage b columns rootOk issued).1
  refine ⟨clock.1,clock.2,inputs.2,baseSize,?_⟩
  intro extra observed generated
  have states := fun fn clean => BarrierChain.recorded (generated fn clean) observed
  constructor
  · intro fn clean
    obtain ⟨len,within,answers⟩ := BarrierReplay.calls (states fn clean)
    refine ⟨len,(QueryReplay.split used extra).mpr ⟨mem,within⟩,?_,
      ReceiptCount.single (p := p) baseSize inputs.2 clock.2 (QueryReplay.bound read) len⟩
    rw [QueryStream.appended,QueryStream.generated p replay,answers]
    rfl
  have ordered := OrderedCohorts.ordered b x worker frames count
  rw [OrderedCohorts.partials] at middle
  have scan := ReceiverProduct.receive (stop := stop) (endSeq := endSeq) valid start shape
    registered height width sizes seen reads source jobs b x room built front mixed ordered
    middle product equal v back within
  obtain ⟨receipt,packets,requests,panels,past,first,base,message,wire,_old,verified⟩ :=
    scan (by
      intro fn clean
      have recorded := states fn clean
      have rootEq : digest d.root = (anchors image tile).root :=
        congrArg CanonicalPanels.Anchor.root registered
      rw [← rootEq]
      exact DrawReplay.order (BarrierReplay.equations recorded) fold)
  exact ⟨receipt,⟨⟨d,ps,entries,all,pre,calls,valid,start,shape,registered,sizes,seen,
    rfl,rfl,replies,place,offset,packets,requests,past,first,base⟩⟩,panels,message,wire,verified⟩

end
end ReceiptStream
