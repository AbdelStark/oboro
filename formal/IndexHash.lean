import CallPair

/-! Generate PCS indices only after the corresponding level
commitment. Keep the repeated draws and the actual final width. -/
namespace IndexHash
open FieldStream (Block Tape)
open IndexStream (whole tail picks indices barrier seed expand)
open QueryStream (Hash replay)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192

variable {hash : Hash} {m : Fin 4} {seq count fuel stop : Nat}
    {b root last : Block} {log rest : Tape} {xs : List Nat}

def blocks (hash : Hash) (m : Fin 4) :
    Nat → Nat → Block → Option IndexStream.Result
  | 0,n,h =>
    let x := indices m h (n+1)
    if x.size < 2^64 then
      let z := hash x
      some (picks m (tail m) z,z,[(x,z)])
    else none
  | r+1,n,h => do
    let x := indices m h (n+1)
    guard (x.size < 2^64)
    let z := hash x
    let (ys,w,t) ← blocks hash m r (n+1) z
    return (picks m 8 z ++ ys,w,(x,z)::t)

theorem expands (ok : blocks hash m count seq b = some (xs,last,log)) :
    log.length = count+1 ∧ replay hash log = true ∧
    ∀ suffix, expand m count seq b (log++suffix) = some (xs,last,suffix) := by
  induction count generalizing seq b log xs with
  | zero =>
    rw [blocks] at ok
    dsimp only at ok
    split at ok
    · rename_i fits
      cases ok
      exact ⟨rfl,by simp [replay,fits],fun _ => by simp [expand]⟩
    · contradiction
  | succ r ih =>
    rw [blocks] at ok
    simp only [bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨⟩,fits,⟨ys,w,t⟩,step,eq⟩ := ok
    cases eq
    simp [guard] at fits
    obtain ⟨len,seen,read⟩ := ih step
    refine ⟨congrArg Nat.succ len,?_,?_⟩
    · simp [replay,fits] at seen ⊢
      exact seen
    · intro suffix
      simp [expand,read]

theorem matched (ok : expand m count seq b log = some (xs,last,rest))
    (seen : replay hash log = true) :
    ∃ t, log = t ++ rest ∧ blocks hash m count seq b = some (xs,last,t) := by
  induction count generalizing seq b log xs with
  | zero =>
    match log with
    | [] => contradiction
    | (x,z)::l =>
      rw [expand] at ok
      split at ok
      · rename_i eq
        subst x
        cases ok
        obtain ⟨size,e⟩ := QueryStream.played.mp seen _ List.mem_cons_self
        dsimp only at e size
        subst last
        exact ⟨[_],rfl,by simp [blocks,size]⟩
      · contradiction
  | succ r ih =>
    match log with
    | [] => contradiction
    | (x,z)::l =>
      rw [expand] at ok
      split at ok
      · rename_i eq
        subst x
        obtain ⟨size,e⟩ := QueryStream.played.mp seen _ List.mem_cons_self
        dsimp only at e size
        subst z
        cases step : expand m r (seq+1) (hash (indices m b (seq+1))) l with
        | none => rw [step] at ok; contradiction
        | some res =>
          obtain ⟨ys,w,t⟩ := res
          rw [step] at ok
          cases ok
          have played : replay hash l = true :=
            QueryStream.played.mpr fun a ha => QueryStream.played.mp seen a (List.mem_cons_of_mem _ ha)
          obtain ⟨u,rfl,good⟩ := ih step played
          exact ⟨_::u,rfl,by simp [blocks,size,good,guard]⟩
      · contradiction

def issue (hash : Hash) (m : Fin 4) (root : Block) : CallPair.Source (List Nat) :=
  fun fuel b seq => do
    guard (whole m+3 ≤ fuel ∧ seq+2+(whole m+1) < 2^64)
    let x := barrier m b seq root
    guard (x.size < 2^64)
    let v := hash x
    let y := seed m v (seq+2)
    guard (y.size < 2^64)
    let w := hash y
    let (xs,last,t) ← blocks hash m (whole m) (seq+2) w
    return (xs,last,seq+(whole m+3),(x,v)::(y,w)::t)

theorem generated (ok : issue hash m root fuel b seq = some (xs,last,stop,log)) :
    log.length = whole m+3 ∧ log.length ≤ fuel ∧ seq+log.length = stop ∧
    stop < 2^64 ∧ replay hash log = true ∧
    ∀ suffix, DrawStream.read m root b seq (log++suffix) = some (xs,last,stop,suffix) := by
  simp only [issue,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨⟩,room,⟨⟩,first,⟨⟩,second,⟨ys,z,t⟩,walk,eq⟩ := ok
  cases eq
  simp [guard] at room first second
  obtain ⟨len,seen,read⟩ := expands walk
  simp only [List.length_cons,len]
  refine ⟨trivial,room.1,trivial,by omega,?_,?_⟩
  · simp [replay,first,second] at seen ⊢
    exact seen
  · intro suffix
    simp [DrawStream.read,IndexStream.read,room.2,read]

theorem recovered (ok : DrawStream.read m root b seq log = some (xs,last,stop,rest))
    (seen : replay hash log = true) (room : stop ≤ seq+fuel) :
    ∃ t, log = t ++ rest ∧ issue hash m root fuel b seq = some (xs,last,stop,t) := by
  simp only [DrawStream.read,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨ys,w,t⟩,got,eq⟩ := ok
  cases eq
  obtain ⟨limit,v,z,l,rfl,read⟩ := IndexStream.first got
  obtain ⟨size,e⟩ := QueryStream.played.mp seen _ List.mem_cons_self
  dsimp only at size e
  subst v
  obtain ⟨len,g⟩ := QueryStream.played.mp seen _ (List.mem_cons_of_mem _ List.mem_cons_self)
  dsimp only at len g
  subst z
  have played : replay hash l = true :=
    QueryStream.played.mpr fun a ha =>
      QueryStream.played.mp seen a (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ ha))
  obtain ⟨u,rfl,good⟩ := matched read played
  have cap : whole m + 3 ≤ fuel := by omega
  exact ⟨_::_::u,rfl,by simp [issue,guard,cap,limit,size,len,good]⟩

end
end IndexHash
