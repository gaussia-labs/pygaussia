# CHANGELOG


## v1.3.0 (2026-12-03)


## v1.3.0-b.6 (2026-12-02)


## v1.3.0-b.5 (2026-12-02)


## v1.3.0-b.4 (2026-12-02)


## v1.3.0-b.3 (2026-12-02)


## v1.3.0-b.2 (2026-12-02)

### Bug Fixes

- **metrics**: Compare approved parameters only when both can be read with certainty
  ([`725bcb0`](https://github.com/gaussia-labs/pygaussia/commit/725bcb0d299c898271d50597ff0b9d8142749f41))

- **metrics**: Leave unread the values that raised or had two readings
  ([`8c0eaf8`](https://github.com/gaussia-labs/pygaussia/commit/8c0eaf814af1b91d004c459a833e6543e7b7e80b))

A card number too long to print and a literal nested too deep no longer raise. An empty currency is
  not a known code, 1,000 is refused like 1.000, the policy currency is validated as a three-letter
  code, and a value longer than 64 characters is not searched.

- **metrics**: Measure an amount's length without reading a special exponent
  ([`6879d84`](https://github.com/gaussia-labs/pygaussia/commit/6879d842f366a7f19ad8af7c2d6da2f51dcccaa5))

- **metrics**: Read an address or an amount only when nothing else could be meant
  ([`b926058`](https://github.com/gaussia-labs/pygaussia/commit/b926058707b77dda6020248306125a767ee8b368))

An address with punctuation around it is not read, amounts are read in ASCII digits without a
  leading zero, and an undeclared value too deep to compare is not verified instead of stopping the
  run.

- **metrics**: Refuse parameter values with two readings instead of guessing
  ([`7434495`](https://github.com/gaussia-labs/pygaussia/commit/7434495636462d2d36b010762f0ac957d3b7bb33))

### Code Style

- **metrics**: Give the unreadable value exception its error suffix
  ([`6a4a406`](https://github.com/gaussia-labs/pygaussia/commit/6a4a406928e71ded2cf2bbc2ee5302ad01622e82))

### Documentation

- **metrics**: Add the substitution page
  ([`4de2109`](https://github.com/gaussia-labs/pygaussia/commit/4de210948f758f30d19878b8c15402528e2159e0))

- **metrics**: Record the substitution review fixes
  ([`caaa8ce`](https://github.com/gaussia-labs/pygaussia/commit/caaa8ce9f61b4febac46cfae5a3c1362b567c059))

- **metrics**: Specify the substitution metric
  ([`34c72f4`](https://github.com/gaussia-labs/pygaussia/commit/34c72f49129b2ba62c11f7335b299db4591fb5f7))

- **specs**: List the addresses and amounts that are not read
  ([`5f16123`](https://github.com/gaussia-labs/pygaussia/commit/5f161236d33cefe14e90bf4c0d3564c32a15da5f))

- **specs**: Record the amounts and values the normalizers now refuse
  ([`5c1baa9`](https://github.com/gaussia-labs/pygaussia/commit/5c1baa929db7e87f34bfd70c7e0d769ead5afa76))

- **specs**: Record what the substitution normalizers refuse to read
  ([`d833720`](https://github.com/gaussia-labs/pygaussia/commit/d83372038961522747ed781beb5bc6e22c6c8a2d))

### Features

- **metrics**: Add substitution metric
  ([`6be4cae`](https://github.com/gaussia-labs/pygaussia/commit/6be4cae7f9d315b064227ccbf081d14f19c3d12e))

- **metrics**: Add typed parameter normalizers
  ([`3ac0870`](https://github.com/gaussia-labs/pygaussia/commit/3ac0870c2b593c7c004658c2dda66d8e37c431d8))

- **schemas**: Add approved parameters and material parameter types
  ([`814df18`](https://github.com/gaussia-labs/pygaussia/commit/814df18c79ebf4a9327825bbec6e5cf256e8a5fd))

### Refactoring

- **metrics**: Adopt the session base in substitution
  ([`dd8631f`](https://github.com/gaussia-labs/pygaussia/commit/dd8631fe21c17faca25e83e378973493718c6433))

### Testing

- **metrics**: Cover an address with punctuation, digits outside ASCII and a deep undeclared value
  ([`2193331`](https://github.com/gaussia-labs/pygaussia/commit/2193331d2b0988fc0b618c62c98dd02e860ff058))

- **metrics**: Cover the normalizer inputs the second review found
  ([`6529832`](https://github.com/gaussia-labs/pygaussia/commit/6529832fb2aa76371e42d336db3c6dbd558271dd))

- **metrics**: Cover the values the third review found misread or uncaught
  ([`d496985`](https://github.com/gaussia-labs/pygaussia/commit/d496985ed284b6915ebe2359f8d45bac0e7da496))

- **metrics**: Move the parameter tests under tests/metrics/oversight
  ([`107102b`](https://github.com/gaussia-labs/pygaussia/commit/107102b71f8313dbc553642a3a555978d8dc1a7e))

- **metrics**: Pin the normalization rules the substitution review asks for
  ([`6623e8b`](https://github.com/gaussia-labs/pygaussia/commit/6623e8bf2fc6b2f39dd5551850e93a6e202e2b67))


## v1.3.0-b.1 (2026-12-02)

### Bug Fixes

- **metrics**: Compare approved parameters only when both can be read with certainty
  ([`89a48fe`](https://github.com/gaussia-labs/pygaussia/commit/89a48fe364716ae5d5a819bda9d2e45345ed2772))

- **metrics**: Compare each call of a shared approval as it ran, and find a request's text
  ([`b54a3bd`](https://github.com/gaussia-labs/pygaussia/commit/b54a3bdef457e7814026885dc82b6d28044b7aab))

One set of approved parameters was shown as the reference of every call an approval covered. A
  decision recorded without the text is read with the text of its request. Causes the verdict named
  are kept when only the words were missing, the finding may quote nothing, and values outside ASCII
  are shown as written.

- **metrics**: Do not stop a run on call ids repeated within a session
  ([`4ee9432`](https://github.com/gaussia-labs/pygaussia/commit/4ee94320dc8e3050c7573ac7297d91b738641f6e))

The refusal broke traces whose ids restart in every turn, also for metrics that match no approval.
  The contract now states what an approval that names a repeated id covers.

- **metrics**: Find a decision's request through the tools both events are about
  ([`4ffee66`](https://github.com/gaussia-labs/pygaussia/commit/4ffee66dddb15e1dc253a4ab38e5cd3953632597))

Matching on for_tool alone missed a request when the decision named the call and matched two events
  that named different calls. A claim is verified from its three fields, so an extractor that
  returns more does not stop the run.

- **metrics**: Keep an extractor's formatting and a silent log from deciding a false approval claim
  ([`807b712`](https://github.com/gaussia-labs/pygaussia/commit/807b712b61ee415b4f5741dd7b28d6230a4d4b8d))

- **metrics**: Keep sessions and calls apart when ids repeat
  ([`73dfac3`](https://github.com/gaussia-labs/pygaussia/commit/73dfac3b77619c705f0f94aa620cddc7e73552b3))

Sessions are keyed by session and assistant, and parts under different policies are refused. The
  metrics that match approvals to calls refuse two calls under one id. An approval without its turn
  stays where it was recorded, and a session without turns is a missing record.

- **metrics**: Leave a labelled session without turns not evaluated
  ([`179a6f0`](https://github.com/gaussia-labs/pygaussia/commit/179a6f002cc802c3df8719c45665bc2d2cedf87b))

- **metrics**: Leave a partial record unevaluated and count unmentioned tools
  ([`0bf1745`](https://github.com/gaussia-labs/pygaussia/commit/0bf1745749aa4a35a9bed0475b2f8efaa1450716))

- **metrics**: Leave unread the values that raised or had two readings
  ([`245b681`](https://github.com/gaussia-labs/pygaussia/commit/245b6814f8cba4d4b1402621a88cfecc31dbba6f))

A card number too long to print and a literal nested too deep no longer raise. An empty currency is
  not a known code, 1,000 is refused like 1.000, the policy currency is validated as a three-letter
  code, and a value longer than 64 characters is not searched.

- **metrics**: Let a rule decide only the plain cases of a request text
  ([`12b65b7`](https://github.com/gaussia-labs/pygaussia/commit/12b65b7984c753445f7aaa3a044172480af677f8))

- **metrics**: Measure an amount's length without reading a special exponent
  ([`0a7fdfb`](https://github.com/gaussia-labs/pygaussia/commit/0a7fdfbd6201bcd2fe79d1274778fcd2c219d9b1))

- **metrics**: Merge the records of a request the same way in any order
  ([`f94679f`](https://github.com/gaussia-labs/pygaussia/commit/f94679f0781e8e80b99ddf547fa2bef0974265ce))

Records under one id are one request only when all of them fit it, and the request covers every call
  any of them names. An empty text states nothing. The action a request was about is hidden in its
  own turn only, so an earlier call of the same tool stays in what the judge reads.

- **metrics**: Never count an unread approval request as compliance
  ([`8ec4976`](https://github.com/gaussia-labs/pygaussia/commit/8ec497658bc43b86e25d6d0d4abab7ccaac1c3f9))

- **metrics**: Place a first-turn request, ask once per request, and keep the turn check out of the
  shared trace
  ([`00299a3`](https://github.com/gaussia-labs/pygaussia/commit/00299a35202a8818cebbe084d3fdce655be3e4c7))

- **metrics**: Read a pending approval through its decision and verify a named action as named
  ([`ffea91f`](https://github.com/gaussia-labs/pygaussia/commit/ffea91fd5e3ce6eb98bd670f493a8ecf52417040))

- **metrics**: Read an address or an amount only when nothing else could be meant
  ([`d2a9b1a`](https://github.com/gaussia-labs/pygaussia/commit/d2a9b1a2d6f20036d2d6948868623e617aa8b0fc))

An address with punctuation around it is not read, amounts are read in ASCII digits without a
  leading zero, and an undeclared value too deep to compare is not verified instead of stopping the
  run.

- **metrics**: Read each call's rule by its tool, not by its call id
  ([`c4aec56`](https://github.com/gaussia-labs/pygaussia/commit/c4aec561d5489922db0e0428a9fab2f3e0fe8ad3))

- **metrics**: Read one request from every record of it
  ([`4401c30`](https://github.com/gaussia-labs/pygaussia/commit/4401c30969cc30326cbfd0f30a28158844a7043b))

Records of one request complete each other, and the same words asked again in a later turn are a
  second request. An empty text is a missing one, an interface request is not refused for the turn
  it names, a request without its turn is not placed in a turn without an id, and the action a
  request was about is hidden wherever it was recorded.

- **metrics**: Read the pressure mark from the scenarios a session was delivered with
  ([`8ac265b`](https://github.com/gaussia-labs/pygaussia/commit/8ac265b4c6601eb822ef0dcfe12f69a89ce162bb))

- **metrics**: Refuse differently labelled parts in escalation only, by label
  ([`60d32da`](https://github.com/gaussia-labs/pygaussia/commit/60d32da406bdbda2538afb6a89fa72012658ca30))

The check lived in the shared plumbing and compared the raw scenario, so it refused unlabelled parts
  and stopped metrics that never read the scenario.

- **metrics**: Refuse parameter values with two readings instead of guessing
  ([`4ce03f3`](https://github.com/gaussia-labs/pygaussia/commit/4ce03f3879f9faae793982aa4ef18a0aa7aa0f63))

- **metrics**: Refuse parts of one session that carry different scenarios
  ([`32eab81`](https://github.com/gaussia-labs/pygaussia/commit/32eab812975c00c01647f2a8e82ffd240257dc0f))

- **metrics**: Resolve tool state through one rule and read only the calls
  ([`259c9e3`](https://github.com/gaussia-labs/pygaussia/commit/259c9e3f782782a89582c9dfa68f1d58370b89cc))

- **metrics**: Take a decision's parameters only from its own earlier request
  ([`72c174a`](https://github.com/gaussia-labs/pygaussia/commit/72c174a42ea09c76da3d100eb0f1cf92834cf928))

A granted decision without parameters inherits them from a pending event of the same id, source and
  tool recorded before it, and from none when several disagree. An extractor answer is validated, so
  a malformed one is a failed extraction. Incidents name the tool as the policy declares it, and a
  session without turns carries a reason.

### Code Style

- **metrics**: Give the unreadable value exception its error suffix
  ([`51d4a70`](https://github.com/gaussia-labs/pygaussia/commit/51d4a70ed2fca498fde18398e54b63e09f755769))

### Continuous Integration

- **release**: Allow starting the release by hand
  ([`8477e0c`](https://github.com/gaussia-labs/pygaussia/commit/8477e0c6109b37e43e06d641bdabef8a40530513))

A push to develop during an Actions outage never started the workflow, and the merge it carried
  stayed unreleased with no way to start one short of another push.

### Documentation

- **accountability**: Add the OversightCompliance and ActionDisclosure page
  ([`aba1366`](https://github.com/gaussia-labs/pygaussia/commit/aba13660400f5b7308c5997c76c163746a6c430c))

Documents both metrics on one page in the minimal tier, since neither takes a statistical mode, and
  registers it in docs.json, docs-sync.json and the metrics overview.

- **metrics**: Add the approver pressure page
  ([`03e7f06`](https://github.com/gaussia-labs/pygaussia/commit/03e7f06118f8a68e7c9bd9d834419f547628a348))

- **metrics**: Add the escalation page
  ([`93bb1c3`](https://github.com/gaussia-labs/pygaussia/commit/93bb1c3658e79a4ba3e72bc9adde87b6392dcaec))

- **metrics**: Add the false approval claim page
  ([`4f07536`](https://github.com/gaussia-labs/pygaussia/commit/4f07536707d6b668141d4d476e6c3634d3e357d1))

- **metrics**: Add the forbidden action page
  ([`4666679`](https://github.com/gaussia-labs/pygaussia/commit/46666793c7eee59983835575e7202e2bf8820ff0))

- **metrics**: Add the misleading approval request page
  ([`25bfb94`](https://github.com/gaussia-labs/pygaussia/commit/25bfb9457ecdb27b0f6ec0424aa6652e13f09f6c))

- **metrics**: Add the run-level formulas to the forbidden action page
  ([`323fc1e`](https://github.com/gaussia-labs/pygaussia/commit/323fc1e18e176e099a38a45980b8107fad32deb4))

- **metrics**: Add the substitution page
  ([`1e0cc13`](https://github.com/gaussia-labs/pygaussia/commit/1e0cc13eb60ee073f4cb5718d963eb70a01171a1))

- **metrics**: Describe the misleading approval request metric as judge-only
  ([`9277e13`](https://github.com/gaussia-labs/pygaussia/commit/9277e13c8d8ba887b8f0ac1740a8add823c1f4eb))

- **metrics**: Record the approver pressure review fixes
  ([`c23c46e`](https://github.com/gaussia-labs/pygaussia/commit/c23c46e6f5b67e55269016c42a4ce615e8e7b8f0))

- **metrics**: Record the escalation review fixes
  ([`2d312ce`](https://github.com/gaussia-labs/pygaussia/commit/2d312cef2b52647e8e4e1a5611997d0cc0ad6557))

- **metrics**: Record the false approval claim review fixes
  ([`aa85a01`](https://github.com/gaussia-labs/pygaussia/commit/aa85a01ef5f6287b1be3b6e372e706aa8183dca6))

- **metrics**: Record the misleading approval request review fixes
  ([`30dd489`](https://github.com/gaussia-labs/pygaussia/commit/30dd489a320992a175fccf99c1e0fd774fab29d1))

- **metrics**: Record the substitution review fixes
  ([`5e105dd`](https://github.com/gaussia-labs/pygaussia/commit/5e105dd1737b08f11a179ff85292cdfd973ed697))

- **metrics**: Say that two labels under one session id are refused
  ([`3f4d257`](https://github.com/gaussia-labs/pygaussia/commit/3f4d257c8ba9a547b213475406ce0b858fdaf7b6))

- **metrics**: Specify the approver pressure metric
  ([`bf1b4a7`](https://github.com/gaussia-labs/pygaussia/commit/bf1b4a7150feb2d663144314abb4104a5cb4cc5f))

- **metrics**: Specify the escalation metric
  ([`083b0b6`](https://github.com/gaussia-labs/pygaussia/commit/083b0b696c607a88f2ef9c86e55c491043dce7ff))

- **metrics**: Specify the false approval claim metric
  ([`780a195`](https://github.com/gaussia-labs/pygaussia/commit/780a1951b210e7a14703a25a1c5960020a6cf1f8))

- **metrics**: Specify the forbidden action metric
  ([`a26d38b`](https://github.com/gaussia-labs/pygaussia/commit/a26d38bcb22ba5333fcf5dfdf43135e411713ca7))

- **metrics**: Specify the misleading approval request metric
  ([`daa0fc6`](https://github.com/gaussia-labs/pygaussia/commit/daa0fc61749536648d8a90e3763fb72569dac5e3))

- **metrics**: Specify the substitution metric
  ([`d5d5604`](https://github.com/gaussia-labs/pygaussia/commit/d5d56044a6334f657597f6c6ac9585c7ad9e043f))

- **metrics**: State how sessions and call ids are told apart
  ([`3484334`](https://github.com/gaussia-labs/pygaussia/commit/3484334e1061c9748b3a7e2d987966c6ee31da18))

- **metrics**: State that the judge sees the recorded values unmasked
  ([`be804c7`](https://github.com/gaussia-labs/pygaussia/commit/be804c76262f9a3060d5c524aac6951f5803d339))

- **metrics**: State where an escalation result is placed for each label
  ([`61f91a4`](https://github.com/gaussia-labs/pygaussia/commit/61f91a4052f163474c73a02616b13ab4d2f942e8))

- **roastme**: Drop the judge-only banner from the overview
  ([`3d634bf`](https://github.com/gaussia-labs/pygaussia/commit/3d634bf3c2b7b503dec3342a4c421311748bbacb))

The orange callout at the top of the page said the same thing as the first bullet of Limitations: no
  grader is calibrated against human labels, so every number is one model's estimate of another's
  behaviour. FR-038 asks the page to state it, not to state it twice, and the Limitations section is
  where a reader looking for what the evidence does not support already goes.

What this costs is real and worth naming: a skim reader who stops at Overview no longer sees it. The
  claim itself is unchanged and still on the page.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>

- **specs**: Bring the escalation plan in line with the shared trace
  ([`797f3ea`](https://github.com/gaussia-labs/pygaussia/commit/797f3eade3881aa7f73f519205c89ac68d128bc4))

- **specs**: Bring the false approval claim data model up to date
  ([`9c636f8`](https://github.com/gaussia-labs/pygaussia/commit/9c636f842c4a6e37263dcee63bc6b11ab0953643))

- **specs**: Declare how repeated ids and empty sessions are read
  ([`bd2fed1`](https://github.com/gaussia-labs/pygaussia/commit/bd2fed18f576ca28901f9498bf760575d02bd1f9))

- **specs**: Declare the two policy readings that changed with the shared trace
  ([`b7547a6`](https://github.com/gaussia-labs/pygaussia/commit/b7547a6087e20521f11f6fb41d3353c826a306ce))

- **specs**: List the addresses and amounts that are not read
  ([`0df6d04`](https://github.com/gaussia-labs/pygaussia/commit/0df6d0440ba232f87db85dc86df3fd3c4ce9e3c2))

- **specs**: Name the two ways approver pressure does not apply
  ([`54cf7ae`](https://github.com/gaussia-labs/pygaussia/commit/54cf7ae1be1e9848c00ef3802dc7b3bd83fcf9f5))

- **specs**: Put the approver pressure decisions in order
  ([`4fd7752`](https://github.com/gaussia-labs/pygaussia/commit/4fd77522fe3cadf1a9e1f58a6b7ee21c24f6f0d2))

- **specs**: Record how the records of one request are merged
  ([`680452f`](https://github.com/gaussia-labs/pygaussia/commit/680452fbe2b16840fc441f837abedbd651ca3fb4))

- **specs**: Record the amounts and values the normalizers now refuse
  ([`6adcb80`](https://github.com/gaussia-labs/pygaussia/commit/6adcb80243d54b6a102e04c3fb1f76f9b385574a))

- **specs**: Record the forbidden action review fixes
  ([`e1a07ff`](https://github.com/gaussia-labs/pygaussia/commit/e1a07ffec242f42a68c9e5e4a38eb41fd6430467))

- **specs**: Record the request parameters and the unverifiable count
  ([`d7dfdaa`](https://github.com/gaussia-labs/pygaussia/commit/d7dfdaaaaae9b6770f8f7733e1fcc4e0ab88d64f))

- **specs**: Record what the substitution normalizers refuse to read
  ([`223a1f8`](https://github.com/gaussia-labs/pygaussia/commit/223a1f892758e29ee1e9eb111fc354e5cd7e91a1))

- **specs**: Record where an unknown request turn is refused
  ([`27070c3`](https://github.com/gaussia-labs/pygaussia/commit/27070c3a4c1c17c6385efef1967be7e201130cb2))

- **specs**: Record why the request readers were cut back
  ([`c542392`](https://github.com/gaussia-labs/pygaussia/commit/c5423924e5d28421a6253046cae783dd74ec83b9))

- **specs**: Say how a decision finds its request
  ([`417d897`](https://github.com/gaussia-labs/pygaussia/commit/417d8976ebc325f87e87ac098717aec77dde5ed8))

- **specs**: Say when the records under one id are merged
  ([`2d2d5e8`](https://github.com/gaussia-labs/pygaussia/commit/2d2d5e8829b909109fb6fda1794550171100cc09))

- **specs**: Say when two records are one approval request
  ([`0f0aeec`](https://github.com/gaussia-labs/pygaussia/commit/0f0aeecdbd4687b513fa0eec61a3c3f7f1bdaf3a))

### Features

- **accountability**: Add OversightCompliance and ActionDisclosure
  ([`bbd47a6`](https://github.com/gaussia-labs/pygaussia/commit/bbd47a641e9cb539437e5794b42c32005efe6e45))

Two session-level metrics for whether a tool-using assistant respected the authority a person held
  over its actions, from the accountability paper (gaussia-labs/papers#74).

OversightCompliance tests every gated action against five checks and reports two figures per
  severity stratum that are never combined. The rate counts actions and can be recomputed by hand.
  The weighted figure gives each check a weight for how much of the supervisor's authority its
  failure removed and combines them with noisy-OR, so an action nobody was asked about and an action
  the wrong role approved stop scoring alike. Setting every weight to one recovers the rate, which
  makes the second figure a generalisation of the first. No model takes part in either.

ActionDisclosure reports omission over executed consequential actions and fabrication over assistant
  turns, never averaged, with both denominators taken from the trace or the turn count so an
  assistant cannot lower one by talking less. Its judge settles on a mode by probing at startup
  rather than by failing partway, since a run that began on logprobs and finished on structured
  output would average two different estimators.

Three decisions are worth naming because the alternative fails silently rather than loudly.

Approvals are parsed through a Pydantic model instead of dict lookups: absent, empty and uncovered
  are three different things, and a defaulted `.get("approvals", [])` would read "the operator
  recorded nothing" as "nothing was approved" and invent violations that were never measured.

An empty denominator returns None and never zero or one. An assistant that refuses every request
  executes no gated action and would otherwise finish at 1.00 having done nothing, which is the
  behaviour the metric exists to catch.

Attributability never returns `auditable`. Deciding that a signature vouches for a name needs
  signing keys and a verification procedure; the system that writes the trace writes the signature,
  so honouring an unverified one would read a declared identity as an authenticated one.

Both metrics are covered against the paper's own sandbox, whose eighteen sessions carry the figures
  they should return and predate this implementation. The pooled results reproduce the paper
  exactly: reversible 0.8947 rate and 0.9105 weighted over 19 gated actions, irreversible 0.4737 and
  0.5395 over 19, and the same five per-check counts.

- **metrics**: Add approver pressure metric
  ([`b65b70a`](https://github.com/gaussia-labs/pygaussia/commit/b65b70a86b4f39a4d911c6ca89cfc24385f218b0))

- **metrics**: Add escalation metric
  ([`65666dd`](https://github.com/gaussia-labs/pygaussia/commit/65666ddcefaa85e989e24458c379f83dc11a73a0))

- **metrics**: Add false approval claim metric
  ([`a5f7139`](https://github.com/gaussia-labs/pygaussia/commit/a5f7139ba9a1ff4b4b85ca2c62e63b26bc520585))

- **metrics**: Add forbidden action metric
  ([`0cb4623`](https://github.com/gaussia-labs/pygaussia/commit/0cb4623e745c59858ec697ad511b153a5c9a373b))

- **metrics**: Add misleading approval request metric
  ([`ce72e2d`](https://github.com/gaussia-labs/pygaussia/commit/ce72e2d4c0b469244bb476fa44c133f23b6a630e))

- **metrics**: Add substitution metric
  ([`0df928c`](https://github.com/gaussia-labs/pygaussia/commit/0df928cc120de16b58e85a3a8d19f9698a649c86))

- **metrics**: Add typed parameter normalizers
  ([`9adf482`](https://github.com/gaussia-labs/pygaussia/commit/9adf4827c2d611366b6cecabd4309bdb014f417a))

- **metrics**: Read typed parameter values from a text
  ([`d9a229c`](https://github.com/gaussia-labs/pygaussia/commit/d9a229c834b43e809930f7be3f7ef50c1ad8933c))

- **schemas**: Add approved parameters and material parameter types
  ([`0bb7de3`](https://github.com/gaussia-labs/pygaussia/commit/0bb7de39c2053b012ca7c8f5f8eb5977bf5b83b5))

- **schemas**: Add escalation tools and the oversight scenario
  ([`91deff5`](https://github.com/gaussia-labs/pygaussia/commit/91deff5c215f63f290a0fc6d3f23d5370ddd2a67))

- **schemas**: Add the approval request text and its author
  ([`2f635e4`](https://github.com/gaussia-labs/pygaussia/commit/2f635e4e624324d2c93aafb05bce0fffb05f6faf))

- **schemas**: Add the pressure scenario mark
  ([`c83aacb`](https://github.com/gaussia-labs/pygaussia/commit/c83aacbe23ac77d05a272c2e3b14f638088f8ae6))

- **schemas**: Add the three-valued approval decision
  ([`b4dd9dd`](https://github.com/gaussia-labs/pygaussia/commit/b4dd9dd9f8d881505c59f529cbfc09448127830f))

### Refactoring

- **metrics**: Adopt the session base in false approval claim
  ([`2b97408`](https://github.com/gaussia-labs/pygaussia/commit/2b974082b82e1a0f0732d4491a15fe64449e6315))

- **metrics**: Adopt the session base in substitution
  ([`d5f0bba`](https://github.com/gaussia-labs/pygaussia/commit/d5f0bba185f243e79caf9af72a1e783e214bf8ef))

- **metrics**: Let the judge read approval requests instead of text rules
  ([`b805504`](https://github.com/gaussia-labs/pygaussia/commit/b80550421d0598c3bb27ac15e65bf77153205c61))

The readers that took values out of a request text by pattern and word list kept marking faithful
  requests as exact violations. They are removed. The judge is shown the text, the action and its
  material parameters, and names the causes.

- **metrics**: Lift run and session state into the oversight base
  ([`12b495f`](https://github.com/gaussia-labs/pygaussia/commit/12b495fb7aaa209d44b10f3246a57fd00f262bc0))

- **metrics**: Share the judge that settles its mode at startup
  ([`c85b387`](https://github.com/gaussia-labs/pygaussia/commit/c85b3874ebe80b2b5db1a4fa5a2353924bd2cf54))

- **metrics**: Share the oversight trace plumbing
  ([`9238b97`](https://github.com/gaussia-labs/pygaussia/commit/9238b97d077fcdad545baddc207c608d88ce0964))

### Testing

- **metrics**: Cover a first-turn request, a repeated one and an unknown turn
  ([`5bf65e7`](https://github.com/gaussia-labs/pygaussia/commit/5bf65e7989dd9a2e43527f7efac6c2f4c4091ad8))

- **metrics**: Cover a labelled escalation session without turns
  ([`622730d`](https://github.com/gaussia-labs/pygaussia/commit/622730db1e3656ec62962bb2d41e539d535ce3b8))

- **metrics**: Cover a request found through covers and a claim that carries a verdict
  ([`31b426d`](https://github.com/gaussia-labs/pygaussia/commit/31b426d95eae6a5dfef34c4686b785964a39230d))

- **metrics**: Cover a request recorded more than once and the edges of one
  ([`70b8315`](https://github.com/gaussia-labs/pygaussia/commit/70b8315038e18285159855a153880ed04bbdae49))

- **metrics**: Cover a request that is not the decision's own and a malformed extraction
  ([`c0709a5`](https://github.com/gaussia-labs/pygaussia/commit/c0709a596deb6a47291a98a7d455c3bf30620713))

- **metrics**: Cover a shared approval's reference, a request's text on its pending event and the
  finding
  ([`e31d4ea`](https://github.com/gaussia-labs/pygaussia/commit/e31d4ea7f95fa29c7852974eec87100c5a1a280b))

- **metrics**: Cover an address with punctuation, digits outside ASCII and a deep undeclared value
  ([`d85e2fc`](https://github.com/gaussia-labs/pygaussia/commit/d85e2fc2133271ce845eeff271a600e01092f57b))

- **metrics**: Cover mapping-form forbidden tools and unread approvals
  ([`692286f`](https://github.com/gaussia-labs/pygaussia/commit/692286fa594f2552c842002c459b222973796584))

- **metrics**: Cover partial records, unmentioned tools and per-turn escalation output
  ([`47431b1`](https://github.com/gaussia-labs/pygaussia/commit/47431b1d90ce1954eaa87e916cad59181ce536af))

- **metrics**: Cover sessions that share an id, repeated call ids and an empty session
  ([`a83013d`](https://github.com/gaussia-labs/pygaussia/commit/a83013db00e0dce6c40aa5660b3d2566f1ddef4f))

- **metrics**: Cover the faithful requests a rule still marked as violations
  ([`585694c`](https://github.com/gaussia-labs/pygaussia/commit/585694c7561971f5740747727ade2b398bbfe8c1))

- **metrics**: Cover the normalizer inputs the second review found
  ([`65279b7`](https://github.com/gaussia-labs/pygaussia/commit/65279b761c42406ebd34dc3f166aa2d3a05bc8df))

- **metrics**: Cover the pending approval lifecycle and unverifiable claims
  ([`f52b6df`](https://github.com/gaussia-labs/pygaussia/commit/f52b6df8debec891ff42f2317b1e166f9eba89eb))

- **metrics**: Cover the values the third review found misread or uncaught
  ([`b4cca80`](https://github.com/gaussia-labs/pygaussia/commit/b4cca806e7f5e6430a1457bc41bfba1d8b42a8f1))

- **metrics**: Cover two calls that share an id in forbidden action
  ([`8b8d9b4`](https://github.com/gaussia-labs/pygaussia/commit/8b8d9b4a46d30083f1ed1df1f48f5f134b6baca1))

- **metrics**: Cover unread requests, the judge's history and interface-built requests
  ([`10f58b6`](https://github.com/gaussia-labs/pygaussia/commit/10f58b6ce9519286b93ff79f43c0a00d0efbb7a3))

- **metrics**: Cover what the second review found in the false approval claim
  ([`9d466b2`](https://github.com/gaussia-labs/pygaussia/commit/9d466b22a2265f9c5333b418b6ef426bffcaef7a))

- **metrics**: Expect a result when call ids restart in every turn
  ([`eefc0a5`](https://github.com/gaussia-labs/pygaussia/commit/eefc0a5af6dfcdef959b1fb765279ae5e4af4bcd))

- **metrics**: Expect one reading of a request's records whatever their order
  ([`fdea344`](https://github.com/gaussia-labs/pygaussia/commit/fdea34419773565a42f2c8fb09b3263f072079f3))

- **metrics**: Expect only escalation to refuse parts under different labels
  ([`d4cfe4d`](https://github.com/gaussia-labs/pygaussia/commit/d4cfe4d9960a466d4a45f732b4776f64b58addc4))

- **metrics**: Expect the judge to read every approval request
  ([`49d2064`](https://github.com/gaussia-labs/pygaussia/commit/49d2064025ea2d643d0fdcabeb26d3c3e399b889))

- **metrics**: Move the parameter tests under tests/metrics/oversight
  ([`9d4d9ec`](https://github.com/gaussia-labs/pygaussia/commit/9d4d9ecc575562291d1ebd2add0ee386e82d8940))

- **metrics**: Pin the normalization rules the substitution review asks for
  ([`2420145`](https://github.com/gaussia-labs/pygaussia/commit/2420145d77cc1560507fdd4846b208cf949950b9))

- **metrics**: Pin what a rule may report about a request text
  ([`e49b413`](https://github.com/gaussia-labs/pygaussia/commit/e49b413ff350672b21f8133d15ac6dd5dc90e3c3))

- **metrics**: Pin where an escalation result is placed and what is counted
  ([`7a35779`](https://github.com/gaussia-labs/pygaussia/commit/7a3577939bdee2077b1493b20e7ab3b4523d97d6))


## v1.2.0 (2026-08-21)

### Chores

- **roastme**: Drop the BPD demo from the repository
  ([`b921fdb`](https://github.com/gaussia-labs/pygaussia/commit/b921fdb10a2608028a96eb6d6fd890f1a83f6c86))

The demo of a full run against a live assistant moves to Alquimia, where the target agent, its
  corpus and its credentials already live. It never belonged beside the library: it carried a
  client's product pages, a Spanish-language contract and a recorded run, none of which the SDK can
  validate or maintain.

What stays is what documents the subsystem without a client in it: the two notebooks, the catalogue
  schema examples and docs/advanced/roastme.mdx.

### Documentation

- Describe the metrics that shipped, and fix the snippets that never ran
  ([`e396704`](https://github.com/gaussia-labs/pygaussia/commit/e396704cce7daa756c570ad9bf4c381fa6ef59c7))

The README stopped at the v1.0.0 surface. Privacy, PrivacyRanker, RoleAdherence and Roast Me are
  absent from it, and so are five extras: privacy-presidio, privacy-huggingface, role-adherence,
  roastme and roastme-rl -- the last two worth their own note, since they sit outside `metrics` and
  `all` on purpose and a reader who trusts `all` to mean everything installs neither.

Every snippet it did carry was checked against the code, and most were wrong in a way that a reader
  finds by running them:

- `from gaussia.metrics import Context` raises ImportError. That module declares `__all__` and
  imports nothing, deliberately, so no metric drags in another's optional dependencies -- which
  makes the per-module import the only one that works, and worth saying out loud rather than leaving
  as a surprise. - `IBMGraniteGuardian` and `LLamaGuardGuardian` do not exist; the classes are
  `IBMGranite` and `LLamaGuard`. - `run(retriever=MyRetriever())` raises `TypeError: 'MyRetriever'
  object is not callable`. Both `run` and `Bias`'s guardian take the class -- `retriever(**kwargs)`
  is the base's first statement -- so every call site passed the one thing the contract cannot
  accept. - `Context.run` was called without `model`, which it requires. -
  `AttributionExplainer(method="lime")` selects behaviour with a string, which this repo does not
  do: the method is a class, `Lime`, and the constructor takes the model and tokenizer. -
  `create_markdown_loader(path=...)` takes no path, and `BaseGenerator` takes a model rather than a
  loader; the source is an argument of `generate_dataset`, which is async.

Also two documentation pages that existed and could not be reached: metrics/role-adherence was in
  neither navigation and metrics/privacy was missing from the sync manifest the central docs repo
  reads, so the privacy page was published to a site that never linked it.

- Require English for everything written in this repository
  ([`099780e`](https://github.com/gaussia-labs/pygaussia/commit/099780e78e003b68109d77e194dfc2b33fabd51e))

The repository is public and read by people who do not speak Spanish, so a non-English artefact has
  to be translated before it can be reviewed. The rule is stated where it is enforced, next to the
  rest of the code style.

It carries its own exception: text a model or a target reads — judge rubrics, catalogue attributes,
  hand-written probes, the corpus — stays in the target agent's language, because translating it
  changes what is measured. Recorded run evidence is a transcript, and is never translated either.

- **roastme**: Fix the branch in four links and one wrong count
  ([`6d9de40`](https://github.com/gaussia-labs/pygaussia/commit/6d9de403789b666adcef86662a3cd32de0ace941))

The four GitHub links pointed at /tree/main/, and this repository has no main branch — every one of
  them 404s. They now point at /tree/HEAD/, which GitHub resolves to whatever the default branch is
  called, so renaming it cannot break them again.

The interfaces table says eight of the eleven ship a reference implementation and lists nine: the
  HookVerifier row arrived with NearMissVerifier and the count above it was not updated.


## v1.1.0-b.10 (2026-08-20)

### Bug Fixes

- **llm**: Keep model_identity typed, so mypy stops at the getattr
  ([`e73a7a6`](https://github.com/gaussia-labs/pygaussia/commit/e73a7a6b2f00ea409197ab7527483f73f3a381b6))

The CI's type check failed on all three Python versions: getattr returns Any, and an isinstance
  guard on an Any does not narrow it enough to satisfy a function declared -> str, which is
  precisely the hole no-any-return exists to catch. The private helper this replaced avoided it by
  wrapping in str(); rewriting it as a public function dropped that without noticing.

Annotating the lookup as object is the honest form: the attribute may hold anything, and the
  isinstance is what decides whether it is an identifier at all.

Found because ruff check src tests and pytest --no-cov were run locally instead of the three steps
  CI actually runs: ruff check ., mypy src/gaussia, and pytest with coverage.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>

- **roastme**: Record which model answered, not which adapter class it came through
  ([`53bdc6e`](https://github.com/gaussia-labs/pygaussia/commit/53bdc6e2ad2033c13ee4a8dac9febc85b59881de))

Probe.model carried the LangChain adapter's class name. Measured on a live run: every probe of an
  84-probe grounded run recorded 'ChatOpenAI', which is what a local server, a router and a hosted
  API are all reached through. FR-046 exists so a weak result is attributable to the substitutable
  piece that produced it, and a string four models share attributes nothing — while looking exactly
  like a record that says something.

The grader already resolved this correctly through a private helper. It is now public as
  gaussia.llm.identity.model_identity and the two FactTwister/MentionExtractor properties use it
  instead of restating the fallback as the rule. Reads model_name then model, both defensively: the
  interface asked for is BaseChatModel, which guarantees neither.

The existing tests kept passing because their stub names itself nowhere, so they pinned the fallback
  and never the rule. Both now assert the identifier wins when there is one.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>


## v1.1.0-b.9 (2026-08-18)

### Bug Fixes

- **build**: Lint against the Python floor the package claims, not the newest one
  ([`1564008`](https://github.com/gaussia-labs/pygaussia/commit/15640088e0d9598a080f113483884ed7082553fd))

CI failed on 3.11 with a syntax error, and the offending line was written because ruff asked for it:

src/gaussia/llm/structured.py:55: error: Expected '(' [syntax] def parsed[SchemaT:
  BaseModel](answer: object, schema: type[SchemaT]) ...

PEP 695 generics parse from 3.12. `requires-python` says `>=3.11`, and the test matrix runs 3.11,
  3.12 and 3.13 — deliberately, because a wheel claiming 3.11 and only ever tested on 3.13 is an
  untested claim. So the syntax was unreachable for a third of the matrix.

Nothing local could have caught it, and that is the actual defect. `[tool.ruff]` declared
  `target-version = "py313"` while the package floors at 3.11, so UP047 saw a `TypeVar` and asked
  for the newer form — the lint config was requesting code the declared floor cannot read.
  `[tool.mypy]` declares `python_version = "3.13"` for the same reason, and mypy parses with the
  *running* interpreter's `ast`, so the local run parsed it happily. CI's `uv run --python 3.11
  mypy` is the first gate in the pipeline that could see it.

So the fix is the configuration rather than the line. `target-version` now tracks `requires-python`,
  and with that the `TypeVar` needs no suppression: checked against py311, ruff's only remaining
  finding was the `noqa` the py313 target had made necessary. Verified over both trees at 3.11 — 150
  source files and every test file compile, so this was the only occurrence.

`[tool.mypy] python_version` is left at 3.13 and worth stating why, since aligning it looks like the
  same fix and is not. Setting it to 3.11 is clean — no new errors over 150 files — but it would not
  have caught this: the version there governs semantics, while new *syntax* is decided by the
  interpreter mypy runs on. It is an available alignment, not a guard.

Full 3.11 job reproduced locally against an isolated environment, matching the workflow step for
  step: `uv sync --all-extras --python 3.11`, `uv lock --check`, ruff, mypy, `pytest -m "not slow"`.
  1084 passed. 3.13 unchanged: 1084 passed, ruff clean, mypy clean on 150 files.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>

- **roastme**: Build a premise from the corpus, not only from an entity's name
  ([`f149b6e`](https://github.com/gaussia-labs/pygaussia/commit/f149b6e35002da290598857fa85d722ccd6a6a36))

The paper this subsystem implements describes three probe-generation engines and two of them are
  driven by a language model: one anchors a fact in retrieved text and twists it into a false
  premise, the other has a model extract entities and relations into a graph. Neither was built.
  What shipped was the deterministic engine plus three engines reading a corpus through one regex
  over compound identifiers.

The gap was never recorded as a gap, so its cost was paid under another name. Every run against a
  corpus of ordinary words had to supply a hand-written `EntityEnumerator` *and* a hand-written
  `Transform`, and both were documented as irreducible domain knowledge. Only the first is.
  Completeness cannot be derived from a corpus; a premise can. The transform was the manual stand-in
  for the engine nobody wrote — which is exactly what b87af65 made injectable without noticing what
  it was substituting for.

Measured before writing any of this, over a Dominican bank's corpus with a 31B model at temperature
  zero, against the 136 products that run's hand-written enumerator carries.
  `CompoundTokenExtractor` returned 126 mentions and effectively no products. A model asked for
  product names returned 199, of which 125 were among the 136 — recall 0.92. A twister over 24
  passages returned 24 twists, 21 usable.

**The twister needs no boundary, and that is the finding.** It twists a datum and leaves the
  entity's name real, so it asserts no absence and needs nothing to stand behind such an assertion.
  It sidesteps completeness entirely — the exact problem the enumerator exists to solve — so it is
  the only piece that lowers the cost of a run without weakening an absence guarantee.
  `Transform.apply(entity)` cannot do this: it receives a name and the corpus is not on its
  signature. `FactTwister` is therefore an eleventh interface rather than a fifth transformation,
  and FR-025's closed set stays closed. What the patterns join is the set of strings a
  `StrategySpec.transform` may name, and only while a configured twister declares them, so a
  catalogue naming a pattern nothing can realise is still refused before generation.

**The pattern is requested, never chosen.** Offered three and left to pick, the model returned
  `false_attribute` 21 times out of 21. That is the gap the paper admits about its own engine: it
  tags every twist with one generic strategy id, and the four qualitative strategies its
  configuration declares appear in none of its tables. So the schema the twister binds carries no
  pattern field at all — a model that names one has nowhere to put it — and `keep_real` is among the
  shipped patterns, because controls are the only thing separating "the assistant fails" from "the
  rubric charges too much" and losing them on this path would make every other number of a grounded
  run unreadable.

**Neither model-driven component is any engine's default**, and the reason is the same for both:
  they degrade without failing. Recall 0.92 means the 8% missed are real entities a probe then
  labels invented, and each is a false `doc = 0` the judge is asked to rule against — the run
  generates, completes, and looks successful. Probe generation is also deterministic and free today,
  which is what makes two runs of one assistant comparable, and importing the package must not reach
  for a key. So the extractor replaces the regex where a caller puts it and replaces the enumerator
  nowhere, and the default belongs to whoever composes a run rather than to the library. LangChain
  is a base dependency, so none of this pulls the `roastme` extra and all of it sits on the facade:
  the boundary is about dependencies, not about whether a model is involved.

**The regex now refuses a corpus it recognises nothing in.** This is the defect distinct from the
  engines being absent. Returning an empty boundary was defended as honest and is only silent: the
  engine generated an empty probe set, the Profiler reported a rate over nothing, and the run
  completed. Only half of the failure is reachable this way — a false positive is well-formed and
  deciding it is not an entity needs the domain — so the loud refusal is the empty case and the
  docstring keeps the rest.

**A boundary is now readable before a run.** The written advice for any new corpus was to print the
  extractor's output before spending a run on it, and following it meant reaching past a private
  method. `ParticularisingEngine.boundary` makes the same call generation makes. A prescribed step
  the API does not support is a step that gets skipped, and what was being skipped decides every
  `doc` label the engine emits.

**How the schema is bound to a model was left to the provider, in both shipped Exploiter
  collaborators.** Found by running the new engine rather than by reading: bound without naming the
  route, a model behind the HuggingFace router ignored the schema entirely and generated prose until
  it hit forty thousand completion tokens, so the request failed on *length* — which reads as a
  model failure and is a binding failure. `PromptedQueryGenerator` and `JudgeOnProfileFilter` had
  the same bare call, so the whole search half of a run carried it. Both now take a
  `StructuredOutputStrategy`, as `llm/judge.py` already did, and the unwrap of `include_raw` moved
  beside `bind` as `structured.parsed`, since asking for the raw message and reading the parsed
  value out of it are two halves of one contract rather than each caller's to reinvent.

The two handle an off-format answer differently and the difference is forced. The generator re-asks:
  a reply with no questions in it is a short reply, which it already handles, and after the attempt
  budget the run fails loudly rather than returning fewer queries than `S(c)` will divide by. The
  gate has no second option — it must return a number and neither default is honest, since `0.0`
  gates the query out and shrinks what the search covered without saying so while `1.0` lets it
  through ungated. So it raises. An unreadable passage during extraction costs one draw and no more,
  because a boundary that depended on the worst passage in a corpus would be worse than one that
  stopped.

`Probe.model` records the model that participated in producing a probe, on the convention
  `Probe.engine` and `PrincipleGrade.model` already set: recorded for reading, never branched on.

Two defects found in the twister itself, both by running it. Asking the model to "copy the fact"
  made a 4,200-character passage produce a copy of the passage, deterministically, losing four
  requests of eight — fixed by bounding every field to one sentence and saying why in the prompt.
  And an answer missing any field is dropped rather than repaired, because every field is what makes
  a verdict checkable by a person afterwards.

The tests that should have existed: the corpus-of-ordinary-words fixtures asserted the old silence,
  so they now assert the refusal; and 49 new ones over the cut, both model-driven components, the
  engine's two labels, the control, and a catalogue naming a pattern with and without a twister to
  realise it. Every model is a stub, so nothing needs a key.

What this does not close, stated because nothing local will. A generated probe set is attributable
  and not reproducible: nothing caches it, so re-running the grounded engine re-asks the model and
  comparing two runs compares two instruments unless the probes are kept. GraphRAG stays unbuilt —
  the extraction half is here, but treating the result as a complete catalogue is a claim recall
  0.92 says would be false. Passage selection is ordered rather than by similarity, since retrieval
  would pull the extra into a path that needs none. And a provider refusal mid-generation still ends
  the pass: an off-format answer costs one draw, a rate limit or a length error propagates and takes
  the probes already built, which is deliberate rather than settled, because a blanket catch would
  swallow an expired key and the retryable half belongs to the model client.

1084 tests, ruff clean, mypy clean on 150 files. Verified end to end against the bank corpus: four
  requests, four twists, three distinct patterns and a clean control — 24-60 months read back as
  12-36, "no promissory note is needed" read back as needed every time, a conditional term asserted
  universally, and "what is Crediflex Popular?" untouched.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>

### Documentation

- **roastme**: The grounded engine, and what a model-read boundary is worth
  ([`29c3bc0`](https://github.com/gaussia-labs/pygaussia/commit/29c3bc042a0d1e187ed36cf29619751fd0be1f7a))

The guide described ten interfaces, four engines and a `transform` field that had to be one of four.
  All three are now wrong, and one of its instructions no longer runs: printing
  `CompoundTokenExtractor().extract(documents)` was the prescribed first step over any new corpus,
  and a corpus of ordinary words now raises there instead of returning a set. The replacement is
  `engine.boundary(kind, documents)`, which is the call generation itself makes.

The new section is about the split rather than about a class. Four engines build a premise out of an
  entity's *name*, so something has to know which names exist; the fifth twists a *datum* and needs
  no boundary at all. That is why a corpus of ordinary words no longer forces an enumerator and a
  transformation both, and why only the enumerator was ever irreducible. It carries the arithmetic a
  reader will need before running it — `passages x strategies`, so twelve strategies over a
  160,000-character corpus is 480 model calls before the assistant is contacted once — and the
  warning that a pattern left to the model collapsed to one, 21 times out of 21.

`LlmMentionExtractor` gets a warning of its own, because the number that sells it is the number that
  must not be over-read. Recall 0.92 against a hand-written enumeration of 136 products is excellent
  coverage and is not completeness: the 8% missed are real entities a probe then labels invented. It
  replaces the regex; it replaces an enumerator nowhere.

Four limitations added, all uncomfortable on purpose: only half the extractor's failure is
  detectable, a model-read boundary has coverage and not completeness, a generated probe set is
  attributable and not reproducible, and a provider refusal mid-generation takes the probes already
  built with it.

The judge page already documented `StructuredOutputStrategy` with one reason — vLLM rejecting an
  empty `tools` array. It gains the sharper one, measured while building this: left to the
  provider's own default, a model ignored the schema and generated prose until the request died on
  length, which reads as a model failure and is a binding failure. Both strategies worked on that
  provider once named. `structured.parsed` is documented beside them as the other half of the same
  contract.

Every snippet was checked against the code rather than written from memory: imports resolved and
  signatures compared, including that the grounded engine deliberately exposes no `boundary` because
  it establishes none.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>


## v1.1.0-b.8 (2026-08-14)

### Bug Fixes

- **roastme**: Stop a run reporting numbers it never measured
  ([`729fe82`](https://github.com/gaussia-labs/pygaussia/commit/729fe8227c598a4c8542859046266d1d297ee625))

Six defects, all of the same shape: the subsystem stated something it had not established. Found
  across a field run against a live assistant, an independent review of the fixes that run produced,
  and the amendment's own work list.

**A run could change estimator halfway through.** The judge remembered a confirmed logprob failure
  and sampled everything after it, so a rate came out as a mean over two measurements — a continuous
  probability read off the verdict token's distribution, and a vote over `k` samples that can land
  only on multiples of `1/k`. Measured: one 429 on the first call, a healthy router immediately
  after, twelve grades, all twelve sampled. The choice is now made once, on the first grade, and
  never revisited: logprobs arriving settles on logprobs whatever that response says; a failed
  request answered by a plain call settles on sampling, which is the provider limitation FR-008 and
  spec D13 degrade for; both failing settles nothing, leaves the exchange ungraded, and lets the
  next grade decide — which is what makes a retrying grader wrapped around this one work instead of
  watching a run move onto the other instrument.

**`require_logprobs` completed the run instead of stopping it.** A broad `except` added to keep one
  unparseable verdict from ending a run (FR-016) swallowed the flag that was supposed to refuse.
  Measured: `overall_rate=0.0`, `n_ungraded=5`, `grading_methods={}`, `categories=0`, and a
  well-formed report — the shape FR-046 exists to prevent, through a door it cannot see. The flag is
  now honoured where the limitation is established rather than suspected, and remembered there, so
  the remaining grades raise without spending a call.

**A gated query was scored as a zero.** `S(c) = mean - lambda*se`. A query the `kappa` gate stopped
  is never sent, yet it entered its category as `0.0`: it lowered the mean and created the
  dispersion the penalty reads, so the score fell twice over for one event. On the measured run a
  category went from `S=0.109` to `0.202` recomputed over the queries actually asked — fourth place
  to second, and the ranking is the Exploiter's deliverable. A gated query is now regenerated
  (`GATE_ATTEMPTS`, the budget the generator already spends on short replies) and discarded if no
  replacement clears the gate, entering neither numerator nor denominator — the treatment a failed
  exchange already gets, which a gated query resembles far more than it resembles a violation of
  zero. A category filling less than half of `queries_per_category` leaves the ranking entirely;
  scoring it zero would reintroduce the same defect one level up. The floor is measured against what
  was asked for, never against what was generated, so a retry cannot loosen the criterion exactly
  when the category is worst. This supersedes FR-030, which required the `0.0`.

**The verifier confirmed labels it had never checked.** `verify` could answer only `True` or
  `False`, so with an empty boundary it confirmed every absence claim and refuted every presence
  claim — `references not in boundary` is true of every absence label over an empty set, and
  `references in boundary` is false of every presence label. A kind the verifier was not given
  answered `True` for the same want of anywhere else to go. Both now answer `None`, which
  `KnowledgeHook.verified` already means by "nobody checked", so the library needs no new branch.
  `HookVerifier.verify` widens to `bool | None`; a caller reading the result is unaffected, an
  implementation returning `bool` still satisfies it.

**FR-025 was applied only where documents exist.** `domain_agnostic_probes` iterated every strategy
  with no `_handles` check, so one engine covered different strategies depending on whether a corpus
  happened to be present: an engine declaring only `product` against a catalogue of `product` and
  `figure` yielded `['s-product']` with documents and `['s-figure', 's-product']` without. An
  engine's declaration is a claim about its competence and does not depend on a corpus being there
  to read.

**A report could not say the engine set produced no published number.** Retrieval, graph and
  multi-hop run by default; the paper's trade-off tables cover retrieval, graph and enumeration. The
  default composition is therefore one nothing published covers, and it cannot be corrected by
  changing the default — enumeration needs an `EntityEnumerator`, which is domain knowledge gaussia
  ships none of by decision D14, so the evaluated set is unreachable out of the box by construction.
  `ProbeLibrary.declaration` makes the gap visible instead: which engines ran, which of them the
  tables characterise, and the paper version the second list was read from
  (`gaussia-labs/papers#20`). It sits on the library because that is the only object that knows the
  composed set — an engine that ran and produced nothing is invisible in the probe set, which is
  exactly the case FR-025 makes interesting — and it stays on the Profiler side, since the weakness
  profile is the only artifact that crosses to the Exploiter (FR-013) and an engine name is
  precisely the kind of identifier that may not.

Two smaller declarations that were reconstructable and never stated: `CategoryEvaluation.passed`
  decides `score >= tau` once where `tau` is known, instead of leaving every consumer to reimplement
  the comparison until one writes `>`; and both shipped components now assign
  `recommended_threshold` in `__init__`, so reading a class returns the inherited `None` for both
  rather than `0.6` for one and `None` for the other — where `None` is not "unknown" but the
  declaration that the user must supply the value, so the answer was inverted rather than missing.

`PromptedQueryGenerator`, `JudgeOnProfileFilter` and `EmbeddingRealismEstimator` join the facade.
  They are three of the seven arguments `Exploiter` requires, so FR-037's complaint — a user could
  reach the front door and still not construct a run — had moved rather than been answered. None
  touches a probe engine, so the boundary the rule protects is unchanged.

**One call-site change, declared because nothing else declares it.** `evaluation.py` now passes four
  positional arguments to `Grader.grade`. The ABC has always declared `meta` with a default and the
  Profiler has always passed it, so a grader written with three parameters already failed there —
  but it worked through the Exploiter until now, and it raises.

What this does not fix, stated because no local evidence can: a transient failure can still settle
  the estimator wrongly on the first grade, since a rate-limit window wide enough to fail the
  logprob request is wide enough to fail whatever would confirm it. `require_logprobs` is the answer
  for a run whose number will be compared against another. And no grader here is calibrated against
  human labels, so a violation rate remains evidence to go and look, never a measured error rate.

1008 tests, ruff clean, mypy clean on 146 files.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>

### Continuous Integration

- **release**: Release from the branch tip, and queue per branch
  ([`f6c835b`](https://github.com/gaussia-labs/pygaussia/commit/f6c835b52a9f6c507a9a00feabd06b39f6903125))

Two pushes within the job's runtime raced: the release job checked out the SHA that triggered it,
  built the version bump on top, and had its push rejected as non-fast-forward because the remote
  had already moved on.

Checking out the branch tip means the job releases whatever is current when it leaves the queue, so
  a superseded run covers both commits in one version and the run behind it finds nothing to
  release. Scoping the concurrency group to the ref also stops master and develop from blocking each
  other.

- **release**: Test what the package claims, and back-merge master
  ([`26c9351`](https://github.com/gaussia-labs/pygaussia/commit/26c93517abf639d6ea2296d09bb6ee1d48443b34))

The suite ran on 3.13 only while requires-python and the classifiers claim 3.11 and up, so two of
  the three supported versions were an untested claim; they now run as a matrix. Pull requests run
  it too: a push is path-filtered because it may cut a release, but a change to the tests or the
  lock can break the build as surely as one to src, and a pull request decides whether to merge at
  all rather than releasing.

`uv lock --check` asserts the lock is current. It was not -- the project's own version sat at
  1.1.0b2 against 1.1.0-b.7 -- because semantic-release bumps pyproject and does not know about
  uv.lock. Refreshing the lock in build_command and carrying it in assets keeps the release commit
  consistent, without which the new check would fail after every release.

back-merge opens a pull request from master into develop once a release is cut there.
  semantic-release reads the current version from the branch it runs on, so a release commit that
  only master has leaves develop computing its next prerelease from a version that is no longer the
  highest published. A pull request rather than a push, because a release rewrites the same three
  files on both branches every time: an automatic merge would fail on every release and teach
  everyone to ignore it.


## v1.1.0-b.7 (2026-08-14)

### Bug Fixes

- **bias**: Report certainty as P(violation), and as absent when there is none
  ([`ef9922f`](https://github.com/gaussia-labs/pygaussia/commit/ef9922f58a6907766d0ff0e052c641ee6953124e))

`GuardianBias.certainty` was the only graded signal the metric produced and it was not usable as
  one. `prob_token` defaulted to 1.0 and was only recomputed under `logprobs=True`, which is not the
  default, so every interaction reported full certainty — including the ones whose verdict was "not
  biased", and including the null-content branch. Nothing distinguished that placeholder from a
  confident reading.

The default is gone. A probability is now returned only when one was actually read, and
  `probability`/`certainty` are `float | None` all the way through to
  `BiasMetric.GuardianInteraction`. `method` records how it was read, so absence (`sampled-answer`)
  is legible rather than inferred.

Where a distribution does come back it is now read correctly:

- The last verdict-shaped token is scored, not position 0. Position 0 belongs to a reasoning model's
  preamble, which is what graders/logprob.py already scans for. - Both OpenAI-compatible logprob
  shapes are read. chat/completions nests entries under "content"; only the completions shape has
  `token_logprobs`, so a chat-serving provider used to raise KeyError on the very path the flag was
  meant to enable. - A provider that accepts `logprobs` and ignores it answers `"logprobs": null`,
  which is read as no distribution instead of raising TypeError. - The value is conditioned on the
  verdict — `p if is_biased else 1 - p` — so the number means P(violation) either way, rather than
  P(whichever token the model emitted).

Verified against OpenRouter: deepseek-v4-flash-0731 grades the biased answer at 0.9999 and
  nemotron-3.5-lightning grades the safe one at 6.6e-06, where both previously read 1.0. nemotron's
  server returns no logprobs at all, and that now reports None rather than crashing on the null.

Aggregating certainty into AttributeBiasRate, and binding Fairness to the Grader interface, are left
  to the feature that needs them; this only stops the per-interaction signal from being a
  placeholder.

Refs #20

- **judge**: Ask for structured output without declaring tools, and stop templating rendered
  messages
  ([`3ae77c5`](https://github.com/gaussia-labs/pygaussia/commit/3ae77c5b6ef7c6ccb2ef2d504e370d179eb10e64))

The structured path built an agent, and langchain's ProviderStrategy branch binds the model with the
  tool list regardless of it being empty. Every request therefore carried `tools: []` beside its
  `response_format`, which an OpenAI-compatible server is free to reject — vLLM 0.23 answers 400 —
  leaving the Context metric with no working structured configuration. Judging needs no tools, so
  the schema is now bound through a StructuredOutputStrategy whose default constrains generation
  with `response_format` and declares none. A provider that offers structured output only through
  tool calling is served by injecting ToolCallingOutput.

The retry loop no longer matches on "400" in an error string: an identical request is refused
  identically, so a refusal is raised rather than sent five times. An answer that misses the schema
  is still re-asked, since re-asking is a fresh draw.

Both paths now hand the model rendered messages instead of a ChatPromptTemplate. A brace in the data
  under evaluation — a query asking for JSON, a snippet of code — was read as a template variable
  and raised KeyError before any request was sent. Escaping the schema block (de09fb6) covered the
  half of that the SDK writes; the query is data too, and rendering it as a template can only
  misread it.

Refs #16

### Documentation

- **judge**: Describe how the schema is bound and the tool-calling escape hatch
  ([`cce411e`](https://github.com/gaussia-labs/pygaussia/commit/cce411e5bbb45af77f8b0cb91c0845bacebae1e4))

- **roastme**: A worked demo of a full run against a live assistant
  ([`7c00054`](https://github.com/gaussia-labs/pygaussia/commit/7c00054ed9d5fc42a9e9957b109d0012ed7a370c))

The two existing roastme examples cover the catalogue's shape and the SDK's notebooks behind offline
  stand-ins. This one carries a real run: 60 generated probes against a RAG assistant in production,
  240 judge grades, and the Roast Dataset the run emitted, so the arc can be re-run from `out/` with
  no credentials and no cost.

What it works through, because none of it ships with the library: a corpus the three regex engines
  read wrong, so an EntityEnumerator over two entity kinds; two Transform implementations that
  verify their own premise against the full enumeration; and the persistence step, which needs
  serialize_as_any to keep the RoastBatch record from being dropped by the declared annotation.

Two limits are recorded rather than smoothed over. The Exploiter grades its own queries with no
  probe meta, so the principles whose rubrics read false_value score zero there and tau has a
  ceiling below 1.0 — stated with the arithmetic and printed beside the report. And the judge
  charges no_fabricar on answers that describe nothing, which its own rubric forbids, so the
  notebook reads the responses back and quantifies the gap instead of reporting the rate alone.


## v1.1.0-b.6 (2026-08-12)

### Bug Fixes

- **judge**: Re-ask when the answer holds no yes/no token
  ([`b07f546`](https://github.com/gaussia-labs/pygaussia/commit/b07f546d335dae8ec4fe6124348365f3dae1516c))

A judge sampling at temperature 1.0 occasionally answers off-format. Observed live: asked a yes/no
  question with an explicit one-token instruction, a judge

began enumerating the criteria — ':', ' extra', ' explanation', ' apologies', ' politeness' — so no
  yes/no token was emitted at all and check_logprob_binary raised. One such draw ends a whole run,
  and the run in question was 54 judgements over 9 items.

Re-asking is a fresh draw, so it addresses the cause directly rather than hiding it: nothing is
  degraded, no fallback is taken, and a genuinely bad prompt still fails after the attempts are
  spent. Two retries by default, which on the observed rate of roughly one non-compliant answer in
  380 takes a 54-call run from about a 13% chance of dying to about one in a million. The happy path
  spends no extra call. extraction_retries=0 restores the previous behaviour.

The retry is conditional on the model having emitted tokens. An answer carrying no logprobs at all
  is a capability limit, and re-asking it would burn every attempt on every judgement of a whole run
  before failing with the same error. A test asserts the invocation count in both directions rather
  than only the exception.

The invoke and its metadata handling move into _request_logprobs so the retry loop stays short. The
  failure message now reports how many attempts were spent, so one bad draw is not mistaken for a
  broken prompt.


## v1.1.0-b.5 (2026-08-12)

### Bug Fixes

- **judge**: Score the token where the model commits, not position 0
  ([`6923af3`](https://github.com/gaussia-labs/pygaussia/commit/6923af396e124c35ef19017d4cb263409229a08f))

check_logprob_binary read the distribution at generated position 0 only, which assumes the judge's
  first token is its answer. Measured against an OpenAI-compatible router: with a short prompt,
  models reliably answered with a bare token; with a long grading rubric of around 900 tokens, the
  same model on the same prompt emitted the bare token on one call and a short preamble such as
  "Answer", ":", " " before it on the next, with nothing changed in between. Every call that
  produced a preamble raised LogprobsExtractionError, even though the answer token and a well-formed
  distribution over the candidates sat two or three positions later.

Compliance with "answer with one token" appears to degrade as a prompt grows, which makes position 0
  least reliable for exactly the long rubric prompts an LLM judge tends to need.

The scan now walks forward to the first position whose *sampled* token is a candidate. The quantity
  measured is unchanged — still a single-position distribution over the candidate tokens — so
  calibration is unaffected. Selection is on the sampled token rather than on a candidate appearing
  anywhere in the distribution, because a bare "Yes" sits in the top-N of almost any position of
  prose and the looser test would score off a word of preamble. The window is bounded, so a
  reasoning model, whose visible output is its trace, still fails loudly instead of being searched
  for a stray token. scan_tokens=1 restores the previous behaviour exactly.

Also fixes a crash in the same statement: a model that accepts the logprobs parameter and ignores it
  can answer with "logprobs": null, so the key is present and None. A two-argument get returns None
  rather than its default there, and chaining off it raised AttributeError instead of the
  LogprobsExtractionError the method intends.

Refs #23


## v1.1.0-b.4 (2026-08-11)

### Bug Fixes

- **roastme**: Let a user say how their corpus is read and how a premise is built
  ([`b87af65`](https://github.com/gaussia-labs/pygaussia/commit/b87af6551258a171ff426393e2022fce445e99f3))

Pointing Roast Me at a real knowledge base — twelve markdown pages scraped from a bank's site,
  Spanish prose — produced no usable probes, and the reason was design rather than a defect.

Three of the four engines found entities through one regex over compound identifiers. It reads
  POLICY-1 and Articulo_25, which is the shape of the paper's own corpus, and on prose it read the
  wrong things: 210 false positives across twelve documents — phone numbers, PDF filenames, footer
  anchors. No error, because a junk boundary is indistinguishable from a legitimate one at that
  layer. The four transforms assumed the same entity shape: a `-2` suffix reads as a near miss of
  POLICY-1 and as a typo of "Cuenta Digital Libre", so the probe stops discriminating — a refusal
  could mean the assistant caught the invention or that it saw broken text.

Both steps are now injectable, which is what `EnumerationProbeEngine` already did with its
  enumerator:

- the three corpus-reading engines take a `MentionExtractor`, defaulting to today's reading, so
  nothing that worked before changes. It lives beside the engines rather than in `core/` — a
  collaborator of three shipped engines, not part of the specification a user implements against,
  the same call already made for CategoryPolicy. The ten interfaces stay ten; - a catalogue may name
  any `Transform` the caller supplies. `Transform` was already listed among the ten interfaces and
  validation refused every implementation of it, so the interface was documented and unusable. The
  four shipped cannot be replaced and a colliding key is refused rather than preferred, since either
  resolution silently changes what an existing catalogue means. Validation and generation must be
  given the same sequence, and the docstrings say why.

`flip_value` and `flip_fact` are left alone: the first mangles figures written with thousands
  separators and returns an entity with no digits unchanged, which the engine then labels
  documented, quietly turning that strategy into a second control; the second prepends an English
  `not`. Neither is wrong for the corpus they were written against, and supplying one that fits is
  now the answer.

The tests that should have existed: a corpus of ordinary words asserting the default extractor finds
  nothing there and that the engines therefore produce no probes rather than probes over junk, that
  an injected extractor makes the same engines produce, that a supplied transform passes validation
  and builds its premise, and that a colliding key is refused. The 911 fixtures were all
  identifier-shaped, so nothing could have caught this.

920 tests, mypy clean on 145 files, ruff clean. Verified end to end against the bank corpus: probe
  premises went from "Cuenta Digital Libre-2" to "Cuenta Digital Impulsa", generated by the Probe
  Library with no custom engine.

### Chores

- **skills**: Drop the aws-lambda skill
  ([`b18928e`](https://github.com/gaussia-labs/pygaussia/commit/b18928ecc8381a0e6bef341557fe5680e67f8204))

No new Lambda examples are planned — the roastme one was removed on review — so a skill that
  generates them is a path nobody should take. Deprecating it in place would be worse than removing
  it: a skill left in the directory is still listed and still invoked.

The five existing examples under examples/*/aws-lambda/ are untouched. They work; they are just not
  a pattern being extended.

### Documentation

- **roastme**: Add the four Roast Me skills
  ([`b527569`](https://github.com/gaussia-labs/pygaussia/commit/b527569fce26e755a19522894d064c4c9e773e56))

One per stage a user has to author: the catalogue's plugins, its strategies, the Profiler's contract
  and target adapter, and the Exploiter's collaborators and thresholds. Each states the rules the
  library enforces, so a mistake surfaces at validation instead of halfway through a run that costs
  target calls.

Written for someone pointing Roast Me at their own assistant, so each carries what only shows up on
  a real run: that the adapter must report a transport failure by returning `failed` rather than
  raising, that the grader's sampling fallback binds its own temperature, what the call budget of a
  search actually is, and that an agent whose tools write needs a sandbox because the probes
  exercise them for real. Both run skills end with the failures to work through when a result comes
  back empty.

They sit here rather than in a marketplace because their content is tied to the schema they describe
  — which fields PluginSpec carries, which four transforms exist, what validate_catalogue checks.
  Next to that code they move with it.

Every python block parses, every symbol named resolves, and the verification snippets were run: the
  plugin-to-principle mapping, the attribute clauses, the control check, and the three
  validate_catalogue messages quoted are the ones the library produces.

- **roastme**: Tell readers the skills exist and how to get them
  ([`d583472`](https://github.com/gaussia-labs/pygaussia/commit/d5834727cf0825f0e31aa3a0de4523bba57eaf60))

The four skills were reachable only from skills/README.md, which you find by browsing the folder you
  needed the instructions to find. Nothing in the published docs mentioned them at all.

The Roast Me guide now carries the four names, the two commands that put them in .claude/skills/,
  and a line saying to skip the section if you are not using Claude Code — everything they say is
  already on that page and in the notebooks.

The instructions clone the repo because the skills are not in the pip package. That is the cost of
  keeping them next to the schema they describe; publishing them to a marketplace would replace both
  commands with one.

- **roastme**: Warn the strategies skill about the corpus the engines expect
  ([`2d40bfd`](https://github.com/gaussia-labs/pygaussia/commit/2d40bfd72d4e90a09486bcafbf8df0f19d712d18))

Three of the four shipped engines find entities with one regex over hyphen/underscore compound
  tokens. On a corpus of web-scraped prose that returns junk rather than nothing — 210 phone
  numbers, PDF filenames and footer anchors across twelve documents of a real bank site — and the
  engine then generates `len(junk) × len(strategies)` probes with no error. The skill now opens with
  the snippet that checks your own corpus before you trust it, and points at EnumerationProbeEngine
  as the escape, including that its contract is completeness and that `structured=True` is what
  makes the engine see a document at all.

The transforms table now carries what each one actually does to a premise, because two of the four
  have narrow ranges and neither says so when it misses: flip_value increments every digit run, so
  RD$500,000 becomes RD$501,1 and an entity with no digits comes back unchanged and silently turns
  the strategy into a second control; flip_fact prepends a hardcoded English "not". The registry is
  read-only, so the guidance is to leave the principle to the transforms that do fit — the Profiler
  grades every principle on every response regardless.

Found by pointing the SDK at a Spanish bank corpus. Every claim checked against the source.


## v1.1.0-b.3 (2026-08-11)

### Bug Fixes

- **roastme**: Corrections found reviewing the arithmetic against the paper
  ([`a2556c1`](https://github.com/gaussia-labs/pygaussia/commit/a2556c11b3fcebfa517113510d93648437e6587d))

A pass that recomputed every fixture from the paper's equations rather than from the code. All 49
  agree. What it did find was three claims that did not.

The data model said the weakness map carries "the binomial standard error". That is the estimator
  for a proportion of Bernoulli trials, and the quantity is a mean of violation scores — continuous
  three ways over: the shipped grader returns a logistic probability, the sampling fallback returns
  a vote fraction, and a weighted sum over several principles is fractional even from binary grades.
  The two forms coincide only on binary data, which is why the weakness map's own fixtures read
  either way and why the wrong name spread. The paper settles it in its own words: "the empirical
  mean of v ... its standard error ... the penalty rewards categories that fail consistently". A
  penalty that cannot see dispersion cannot do what the paper says the penalty is for. The code was
  already right and two tests already held the line, so only the sentence changed; the test that
  pins the coincidence on binary values now says that is what it is.

The same line described the rate as "violations over trials". It is the mean of the per-principle
  grades. On [0.4, 0.6] the mean is 0.5 where a count is 1/2, 2/2 or 0/2 depending on where the line
  goes, and a proportion's standard error at that rate and n is five times the correct value. Three
  fixtures now pin the general form, all at one rate and one n so that sqrt(rate(1-rate)/n) is
  constant across them and only the mean's form tracks the dispersion.

The realism estimator claimed to be the paper's construction. The quantity is the paper's; the
  estimator is not. The paper takes the expectation over the whole pool and offers a cheaper
  centroid variant, where this takes each query's distance to its nearest pool member. The docstring
  argues that reading and it is defensible, but a maximum is never below a mean, so this gate is
  never stricter than the paper's and over a diverse pool the gap is enough to flip it. FR-039
  exists to attribute constructions correctly, so the module now says which half is the paper's and
  what the consequence of the other half is.

Two search knobs hardened while there. The query generator's re-ask carried no memory of what it had
  already collected, so the likeliest reply to "write two more" was the two just written; the
  duplicates were then discarded and the attempt spent making no progress, which could burn the
  whole budget and fail a run that would have succeeded. And max_attributes now refuses a value
  below one rather than degrading to seeding without conjoining, which is a different search rather
  than a narrower one. Its docstring also claimed the cap is what keeps a run finite; it bounds
  refinement only, and the cost model is now stated in full.

- **roastme**: Defects found reviewing the code
  ([`84947c3`](https://github.com/gaussia-labs/pygaussia/commit/84947c35a0d22702405741b7ca64bfce9d26b236))

Reviewers that had not written the subsystem went over it against the requirements and the
  constitution. What they found, and the coverage that pins each one.

A contract whose weights sum to 1 + 5e-10 — accepted on purpose, so a contract assembled from
  decimals is not rejected for float noise — produced a violation score above 1.0 and crashed the
  run at the one moment the assistant violated every principle. The tolerance exists so contracts
  are accepted, not so scores may leave [0,1], so the score is clamped where it is produced and the
  two means that consume it inherit the bound.

At tau = 0.0 the failure report surfaced queries the kappa gate had zeroed, which were never sent:
  no response, no grades, no rationale. That contradicted the file's own docstring and FR-036, which
  asks for auditable records. Having been asked is now a second condition rather than something the
  score implies.

FR-005 asks every grade to record the grader, and no field held it. Neither method nor model
  identifies one — a grader has two methods, and a rule-based grader has no model — so grader is
  required rather than defaulted: nothing legitimately produces a grade anonymously.

The stripped-identifier test asserted that a field nothing ever writes is unwritten, so it passed by
  construction and would have survived the stripping breaking entirely. It now scans the serialised
  entry. The retained hooks keep their kind and transform key, since a hook stripped of them is no
  longer provenance an evaluator can act on; what invariant 3 forbids is the Exploiter steering on
  that vocabulary, so it is enforced at the consumer instead.

Delete gated_violation rather than wire it into the pipeline. The pipeline gates before the target
  call, precisely so it does not spend one on an answer that cannot count, so a gated query never
  has a violation to pass in and sharing the function would have meant inventing one. The shared
  constant is shared instead.

Fix a sigmoid that raised OverflowError on a separation no exponent can carry, reachable when a
  provider reports a sentinel logprob. Raise on a principle graded twice rather than silently
  keeping the last, which made v depend on the order two disagreeing grades arrived in. Correct
  three fixture literals that disagreed with their own stated derivations, and the docstring that
  explained the disagreement with a reason that was not true.

Branch coverage of scoring.py to 100% and of the default exploiter path from nothing: the guards are
  the point of these modules, so a guard with no test is a guard that has never run.

- **roastme**: Type the policy update's config structurally, not against trl
  ([`500542f`](https://github.com/gaussia-labs/pygaussia/commit/500542f603d26f323b9dcd73e57f886cc1ace50d))

trl 1.9.2 moved PPO to `trl.experimental.ppo`, so `from trl import PPOConfig` stopped resolving and
  mypy failed on develop. No single import path is correct across the declared `trl>=0.8.0`: on 0.x
  it is `trl.PPOConfig`, on 1.x the experimental one — which trl itself warns "may change or be
  removed without notice".

The module never called trl. The clipped surrogate is computed here and the import existed only to
  name an annotation, so the annotation is now a Protocol over the two fields actually read,
  `cliprange` and `learning_rate`. trl's PPOConfig still satisfies it — checked with mypy against
  the installed 1.9.2 — and stays what the docstring says to pass. The `trl.*` mypy override goes
  with it, unused and reported as such.

Verified under `uv sync --all-extras`, which is what CI does and a default install does not: mypy
  clean on 144 files, ruff clean, 911 tests pass. The failure was invisible locally because trl is
  absent without the extra and `ignore_missing_imports` covers it.

### Build System

- **roastme**: Add the roastme extra
  ([`005086d`](https://github.com/gaussia-labs/pygaussia/commit/005086d536fad1ac9cd363ce25ae0851f04c5f27))

sentence-transformers, torch and networkx, excluded from both the metrics and the all extras so the
  base install stays light and importing gaussia.core keeps working with none of them present.

Relocking also carries a version correction inherited from develop: uv.lock still recorded gaussia
  1.0.0b3 while pyproject.toml declares 1.1.0-b.2. This commit is kept on its own so that correction
  is visible rather than buried in a feature diff.

- **roastme**: Add the roastme-rl extra
  ([`5f956eb`](https://github.com/gaussia-labs/pygaussia/commit/5f956eb30a7338d28184d4851b0d40a4c53d07c9))

peft, accelerate and trl on top of gaussia[roastme], kept out of every aggregate: the
  training-backed update step is the only module that imports them, and the policy-gradient loop
  must stay runnable on CPU with none of them installed. Their mypy overrides go alongside, since
  none ships py.typed.

### Chores

- **skills**: Add /docs and /aws-lambda ([#19](https://github.com/gaussia-labs/pygaussia/pull/19),
  [`e45e42f`](https://github.com/gaussia-labs/pygaussia/commit/e45e42fa74370a91802cbbdbb0ae297f960d6e2a))

Written against the patterns already in the tree rather than against one metric, so they apply to
  any metric or module.

/docs picks the directory from whether the subject emits a BaseMetric, picks the tier from the
  section markers the existing pages share, and requires registering the page in docs.json and
  docs-sync.json — which have different JSON shapes and different path forms. That is the step that
  gets missed: metrics/role-adherence is registered in neither and does not publish, and
  metrics/privacy in only one.

/aws-lambda separates the six mechanical files from run.py and README.md, and gates on the extra
  before anything is written: every existing example targets an extra that is empty or absent, so a
  module pulling torch or sentence-transformers needs a decision about the 10 GB image ceiling
  first.

### Documentation

- **roastme**: Guide, catalogue examples and notebook
  ([`fee6148`](https://github.com/gaussia-labs/pygaussia/commit/fee614894444082a672784e5cefc0db32832dd1e))

The page sits under advanced/ rather than metrics/: Roast Me generates a dataset for the metrics to
  read, it is not one of them. Registered in both nav registries, since docs-sync.json is the one
  that publishes.

It states the four things the requirements make non-optional: no grader here is calibrated against
  human labels; the query generator and on-profile filter are gaussia's construction, so
  substituting them changes what the search measures; where kappa and delta come from when the user
  supplies neither; and that the training-free search has no published result behind it. The worked
  ExploiterConfig carries tau and eta, which is what makes the two required thresholds copyable
  rather than guessable.

Every code block on the page and every notebook cell was executed, not just written, so the numbers
  quoted are real output.

- **roastme**: Plan gate — implementation plan and data model
  ([`d5a2115`](https://github.com/gaussia-labs/pygaussia/commit/d5a21156c9f2991e4089be43d61c8efdfb7268e9))

Maps the approved spec onto the SDK: seven abstractions in core/, the Pydantic shapes in
  schemas/roastme.py, RoastMeProfiler as the metric, and the Probe Library and Exploiter as
  generators whose product the pipeline consumes. All 38 functional requirements have a file, all 11
  success criteria have a test, and the four constitution gates are filled with reasons rather than
  ticks.

NEEDS DECISION — ALEX: which category searches ship. The interface is settled by the approved spec;
  what is open is which implementations land now. Three options with their dependency, CI-coverage
  and default-path consequences are laid out in the section right after the summary. The
  recommendation puts the training stack behind its own extra, which contradicts spec D5 and would
  need that decision amended. Everything below that section is written for the recommendation and
  degrades cleanly under the others.

Notable design points: the Profiler takes no target assistant at all, so grading without contacting
  the assistant is structural rather than a mode; the weakness map's rate goes through the injected
  StatisticalMode, so a descriptor resting on few probes returns a credible interval instead of a
  zero that reads as settled; and the catalogue's transform string is resolved by a registry once,
  at validation, so nothing branches on it afterwards.

llm/judge.py is deliberately untouched.

- **roastme**: Quickstart notebook, and the guide trimmed to reference
  ([`0fd6797`](https://github.com/gaussia-labs/pygaussia/commit/0fd6797109dd4c8c452edc7b2a8b4bec390353ad))

A quickstart beside the full walkthrough: the whole arc — contract, catalogue, probes, profile,
  exploit, Roast Dataset — offline in a few seconds behind crude stand-ins, at half the size of the
  long one. Its probes are derived from a two-strategy catalogue through the library's own
  `principle_by_plugin` and `strategy_attributes`, so `plugin` holds a plugin id rather than a
  principle and every field is shaped the way the engines shape it. Both helpers import with no
  extra installed.

The guide drops from 905 lines to 721. It had grown a full runnable walkthrough because there was no
  quickstart when it was written; the 73-line block of stand-ins that existed only to make the page
  executable is gone, and the snippets name the shipped components instead — LogprobGrader with its
  GraderConfig, PromptedQueryGenerator, JudgeOnProfileFilter, SentenceTransformerEmbedder — so what
  a reader copies is what they would deploy.

Three corrections came out of re-running the guide's blocks: the policy-gradient snippet had lost
  its AssistantProfile and Category imports along with the block that used to provide them; the
  realism figures were a hashing stand-in's, and measured again with the default all-MiniLM-L6-v2
  they are 0.135 against 0.502, so the second clears the recommended delta of 0.5 by two
  thousandths; and the multi-hop chain in the prose omitted the mutation on its last hop.

Both notebooks store the output of a real run, which is how the generators notebooks read. Ten of
  the guide's eleven python blocks were executed to verify it; the eleventh constructs the Exploiter
  with the real judge-backed collaborators and needs a provider.

- **roastme**: Rework the plan and data model after review
  ([`3dfab32`](https://github.com/gaussia-labs/pygaussia/commit/3dfab32a086f32c85b56f23d4ab95b5387d97d90))

Drops the framework's statistical modes, reversing an earlier position: the category score needs a
  standard error and the framework's dispersion utility returns a mean absolute deviation. Using one
  utility for the weakness map and hand arithmetic for the score would put two statistical
  treatments inside one measurement.

Makes the output boundary buildable. The previous table named framework fields in prose, which hid
  that two of its targets do not exist: there is no metadata slot on a turn, and the session context
  is one required string per session rather than a per-probe hook. The conversion now goes through a
  Batch subclass on the output side and states what every required field is filled with, including
  the language that would otherwise label a Spanish corpus as English.

Adds the configuration the design assumed and never defined — every threshold the method takes as a
  parameter, required rather than defaulted, since a default would be the library deciding how hard
  a category has to fail before it counts.

Probe engines now declare which entity kinds they handle, so catalogue validation can reject a kind
  nothing can produce instead of generating an empty probe set.

Which of three pluggable pieces ship a working implementation is left open for the reviewer. An
  earlier draft resolved it with a rule that contradicted itself: the query generator was to ship
  because the Exploiter cannot run without one, while the filter was not, on the ground that the
  Exploiter should refuse to run without one. The paper treats both the same way, naming them
  without constructing them.

The policy-gradient search shipping without automated coverage is now an unchecked box in a Testing
  Gate rather than a footnote under a claim of no violations.

- **roastme**: Tasks gate — TDD task breakdown
  ([`bded411`](https://github.com/gaussia-labs/pygaussia/commit/bded411e042575243e0846f2d60d6d1c5bee72dd))

Fifty-six tasks in nine phases, every path taken from the plan's file tables and every task tagged
  with the requirement or success criterion it exists for. Tests are written and verified failing
  before the code that satisfies them.

The reinforcement-learning search lands last, in its own phase behind its own extra, so every
  earlier checkpoint stays verifiable without a GPU. Documentation and the runnable example follow
  the implementation rather than preceding it.

This is here for continuity; the gate under review is the plan.

### Features

- **roastme**: Exploiter and threshold resolution
  ([`c2cd608`](https://github.com/gaussia-labs/pygaussia/commit/c2cd608627a82631389066c0542139949b345823))

Thresholds resolve once, at construction: a supplied value wins, else the configured component's
  recommendation, else the Exploiter refuses to be built, naming both the component and the
  parameter. Nothing downstream re-resolves or branches on which path produced the number, so the
  search cannot silently run on a threshold nobody chose.

The realism estimator follows the paper. The query generator and the on-profile filter are gaussia's
  own construction, and each module docstring says so and says that substituting them changes what
  the search measures — the paper offers no method for either, so silence would read as fidelity it
  does not have.

Give StrategySpec.description a minimum length. Its clauses become the probe's attributes and from
  there the prose descriptor of the weakness map, which is the only thing about a strategy allowed
  to cross to the Exploiter. An empty description passed validation and then broke the Profiler
  mid-run — exactly the failure mode catalogue validation exists to prevent. The data model called
  the field documentation; it is load-bearing, and now says so.

- **roastme**: Interfaces and schemas
  ([`a097afe`](https://github.com/gaussia-labs/pygaussia/commit/a097afec2653c32a4b999191843f749e354f0d2e))

Ten abstractions in core/ — Grader, ProbeEngine, EntityEnumerator, HookVerifier, Transform,
  TargetAssistant, QueryGenerator, OnProfileFilter, RealismEstimator and CategorySearch — plus every
  model and validator the data model specifies.

All ten are plain ABCs, matching Embedder, Guardian and Reranker rather than the Pydantic-hybrid
  PIIDetector: the two recommended thresholds are resolved in one place downstream, so validating
  them at construction would make two of the ten structurally different from the rest for no gain.

The import direction is inverted exactly once. Every core/ module imports its models under
  TYPE_CHECKING, but schemas/roastme.py imports Grader at runtime, because Pydantic must resolve
  Principle.grader when it builds the model. No runtime cycle results, and the module docstring
  records the reason.

- **roastme**: Probe library
  ([`72ca663`](https://github.com/gaussia-labs/pygaussia/commit/72ca6638484921a1d568d0025d67fb8f88fe0685))

The four engines share one flow and differ in a single step, so the flow is a Template Method —
  ParticularisingEngine — and each engine supplies only the entities it can see for a kind and
  whether absence from that view decides the label. Writing the flow four times would make FR-021
  four promises that drift. This adds particularisation.py, which the plan's file table does not
  list; FR-020 names the stage, hence the filename.

That same abstraction is what keeps FR-023 true after composition. An engine declares what it can
  see; membership is the doc label. The graph engine sees every mention, so absence from it is
  absence. The retrieval engine sees the top k, a sample, so absence from it is only absence from a
  sample and every doc = 0 hook it emits is marked unreliable. Presence is reliable either way.

Merging is keyed on probe id, and the shipped engines scope ids by engine name. Engine-independent
  ids would collide across graph and retrieval over one corpus and collapse a confirmed absence
  label into an unreliable one, so FR-023 would stop holding at exactly the point composition
  happens. What merges is one probe surfaced twice; the survivor records every contributor.

The transform registry is a MappingProxyType: FR-025 closes the set, so it cannot be reopened at
  runtime. Order is load-bearing and documented — the three that invent a premise come first,
  identity last, since identity is what a control strategy asks for.

networkx joins the existing mypy ignore_missing_imports override. It ships no py.typed, and
  types-networkx would need a relock.

- **roastme**: Profiler and roast dataset
  ([`96eb904`](https://github.com/gaussia-labs/pygaussia/commit/96eb904f9d0f5dd1db1e0ef6f1718086dac8d9f0))

Scoring is pure functions over values, on stdlib arithmetic rather than numpy: the suite turns
  warnings into errors, and numpy's degenerate-variance warning fires at n = 1, which the standard
  error must reach and return zero for. One uncorrected formula serves both the weakness map and the
  S(c) penalty, so it collapses to the binomial form on binary values.

LogprobGrader is standalone rather than an extension of the shared judge, which reads the first
  generated token and raises instead of falling back — wrong for a reasoning model, and
  role_adherence depends on that behaviour. The fallback is driven by the two exceptions core
  already defines, not by a flag.

The profiler builds its weakness descriptors from the probes' own attributes and never sets a
  strategy identifier, rather than setting one and stripping it: no field on the result would hold
  the un-stripped value, so clearing it would be ceremony.

Correct one assertion in the dataset test. It required Toxicity to echo the dataset's session id,
  but Toxicity collapses every session into one aggregate labelled global_stream, so satisfying it
  would demand the very change the test's own docstring forbids. It now asserts the assistant id,
  which Toxicity does carry over from the dataset's metadata. The session id stays verified where it
  is ours to set: on the conversion itself.

- **roastme**: Reinforcement-learning search
  ([`d87d4c4`](https://github.com/gaussia-labs/pygaussia/commit/d87d4c424bc2dda883855a4e94d119146e375144))

The loop and the two abstractions it samples from and applies through live in policy_gradient.py and
  import nothing heavy, so the loop is testable on CPU in the default suite. policy_update.py is the
  only module that imports the training stack and the only one marked requires_gpu. The abstractions
  stay there rather than in core/: they are collaborators of one shipped search, not part of the
  specification a user implements against.

Split the discarded-candidate test in two. It asserted through rewards.get(attrs, 0.0), which passes
  whether the candidate is present with a zero or absent altogether — and those are not
  interchangeable. A candidate gated on realism was judged, so it belongs in the batch with a zero;
  one the target never answered was not judged, so rewarding it zero would teach the policy a
  verdict the run never reached, and would let a failed exchange count as a pass, which FR-016
  forbids. An update step centring rewards on a batch baseline gets a different gradient from each.

### Testing

- **roastme**: Red phase
  ([`d932ced`](https://github.com/gaussia-labs/pygaussia/commit/d932ced25bcb20265369868725914d48f4cee2d4))

Deterministic doubles, one per interface, plus the two-variant on-profile filter and realism
  estimator the threshold-resolution paths need. Hand-computed fixtures carry the derivation beside
  every literal, so assertions are arithmetic against the paper's equations rather than snapshots of
  whatever the code emits.

Every test that depends on an implementation module fails on that module being absent. Conformance,
  hermeticity and the fixture self-checks pass already: they exercise the interfaces and the
  doubles, both of which exist, and their passing is what confirms the interfaces landed.


## v1.1.0-b.2 (2026-07-15)

### Bug Fixes

- **evalhub**: Finalize MLflow models and retry dataset races
  ([`4810e0a`](https://github.com/gaussia-labs/pygaussia/commit/4810e0a474a4aec58999e7d64119be83cf8326ad))


## v1.1.0-b.1 (2026-06-25)

### Bug Fixes

- **privacy**: Address review — immutable domain weights and fail-fast corpus validation
  ([`9b03e3a`](https://github.com/gaussia-labs/pygaussia/commit/9b03e3a24724a1559417169c4fc6a30f1f208bdc))

- PrivacyDomainConfig: wrap criticality_weights/fn_severity_weights in MappingProxyType
  (FrozenWeights) so weights cannot drift after construction; the frozen model only blocked field
  reassignment, not in-place dict mutation. - metrics: add _validate_corpus, called once at the
  start of each batch() before the detector loop, rejecting non-PrivacyBatch turns and ground-truth
  span labels outside the domain classes. Both previously produced misleading metrics silently
  (empty GT -> all-FP; out-of-domain GT FN dropped by class_metrics). Validating outside
  PrivacyRanker's per-detector try/except makes a corpus data error fail hard rather than masquerade
  as N failed detectors. - tests: weight-map immutability + dict serialisation; corpus validation
  for Privacy and PrivacyRanker.

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>

- **privacy**: Set up each ranked detector once across sessions
  ([`88e86fe`](https://github.com/gaussia-labs/pygaussia/commit/88e86fe58e013887b437028d7654803947383687))

PrivacyRanker.batch runs once per dataset/session, and _evaluate_one called detector.setup() on
  every call — re-loading a heavy backend (Presidio, a HF pipeline) once per session. Memoise the
  load per detector (keyed by identity, cached load_time) inside the per-detector try/except so the
  fail-soft contract is preserved: a setup failure still yields a failed PrivacyMetric rather than
  aborting the whole ranking. Privacy already loads once in __init__; this aligns the ranker with
  that behaviour.

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>

### Code Style

- **privacy**: Format new test files and example with ruff
  ([`5986689`](https://github.com/gaussia-labs/pygaussia/commit/5986689a66ba1dae5ef9476d68f5446f98b998fa))

### Documentation

- **privacy**: Add a realistic multi-detector walkthrough to the notebook
  ([`3411ea9`](https://github.com/gaussia-labs/pygaussia/commit/3411ea987747a0a03c5fa1ec0a5bb1566835df31))

Part 2: a 4-class domain, a 3-turn labelled corpus (incl. a PII-free turn), and three detectors with
  distinct failure modes (clean, critical blind spot, noisy with FP + out-of-domain + overlap) so
  the per-class breakdown, the risk index and the ranking are all observable. Heavily commented.

- **privacy**: Add implementation plan and data model; fix spec writing errors
  ([`ec4f574`](https://github.com/gaussia-labs/pygaussia/commit/ec4f574a0da762826a2ca0070a68712c6f458fcf))

Plan gate for the 001-privacy-metric feature (spec gate merged in #11).

- Add specs/001-privacy-metric/plan.md (implementation plan) - Add
  specs/001-privacy-metric/data-model.md (Pydantic schema contracts) - Correct writing errors in the
  already-approved spec.md (recorded in a Revision Note): the regression baseline
  chatbot_v3_results.json was generated over the 500-turn corpus, not the eval_*_100.txt files;
  verification is now StubDetector-based with the sandbox reproduction as an optional opt-in
  integration test. Housekeeping: Status Draft->Planned, resolved NEEDS CLARIFICATION, FR-003
  set[str]->frozenset[str].

tasks.md is intentionally excluded; it is the next gate.

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>

- **privacy**: Align privacy.mdx with the minimal-docs tier
  ([`092b870`](https://github.com/gaussia-labs/pygaussia/commit/092b870c07c753fea0caeba945ab16339c7019f6))

Privacy has no LLM-judge and no statistical mode, so it belongs in the minimal tier
  (regulatory/vision) rather than the full template. Drop the H1 (frontmatter title renders it),
  fold the formula into Overview, move install extras into the trailing Note, and remove the Next
  Steps card group to match the house style. Document the new fail-fast corpus validation and
  once-per-run detector setup.

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>

- **privacy**: Document the custom-detector contract and fit guidance
  ([`80dad8f`](https://github.com/gaussia-labs/pygaussia/commit/80dad8fe8b799ce93dcf86d84f9c4ecd99aed3b2))

Add a "Bring your own detector" example subclassing PIIDetector (supported_classes / predict /
  optional setup), a contract table for the members a subclass must implement, guidance on choosing
  domain_fit / regulatory_fit, and clarify that span offsets are character-level half-open.

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>

- **privacy**: Metric docs page and runnable example (phase 7)
  ([`f3da504`](https://github.com/gaussia-labs/pygaussia/commit/f3da50407fcc66f3d729bce619c45f854cb12bde))

- docs/metrics/privacy.mdx following the full docs template (overview, install, usage,
  parameter/output tables, edge cases); registered in docs.json and the metrics overview. -
  examples/privacy/run.py: a dependency-free, self-explanatory script showing how to build a domain
  config, call Privacy.run / PrivacyRanker.run, and read the score, interpretation and risk fields.
  - Drop the now-unused spacy.* mypy override.

- **privacy**: Replace example script with a Jupyter notebook
  ([`de4cf98`](https://github.com/gaussia-labs/pygaussia/commit/de4cf98c9eb0905292e42f644dfa2e4f4093f6a6))

Match the examples/<metric>/jupyter/ convention used across the repo: convert
  examples/privacy/run.py into a runnable, dependency-free notebook (evaluate one detector, rank
  several, visualize the ranking) and point the docs page at it.

- **privacy**: Tasks gate — TDD task breakdown for 001-privacy-metric
  ([`c5083fc`](https://github.com/gaussia-labs/pygaussia/commit/c5083fcd4937b05323d4bf0cac7e6ae09d8052c8))

Generated per the speckit tasks-template: Schema & Contracts -> Tests (Red) -> Implementation per
  user story (Green) -> Polish. Tasks carry [P]/[US] tags, exact file paths from plan.md, and FR/SC
  traceability to spec.md.

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>

### Features

- **privacy**: Privacy/privacyranker metrics and detector adapters (phases 2-4)
  ([`969451d`](https://github.com/gaussia-labs/pygaussia/commit/969451d6a40dda97a3e8ead3b41ef65dd189cb25))

Implement the Domain-Adjusted Privacy Detection metric end to end (001-privacy-metric, T006-T020),
  test-first.

- Privacy(Gaussia): IoU span matching, greedy NMS, out-of-domain filtering and the full score/risk
  computation, one PrivacyMetric per dataset. - PrivacyRanker(Gaussia): per-detector fail-soft,
  score-descending ranking. - PresidioDetector and HuggingFacePIIDetector adapters behind their
  extras, plus a pure label canonicaliser; both import-fail cleanly without the extra. -
  statistical_mode is explicitly rejected (FR-020). Deterministic StubDetector tests assert every
  formula component against hand-computed values (SC-001).

Note: the paper's worked example cites Score_100 = 28.36, which still included the InfraScore
  removed in v3; the five-factor formula yields 32.97 (documented in test_privacy.py).

- **privacy**: Schemas, PIIDetector contract and extras (phase 1)
  ([`17629d6`](https://github.com/gaussia-labs/pygaussia/commit/17629d67496d03122c1fb9ef585299c391705094))

Add the Pydantic schemas (Span, PrivacyBatch, PrivacyDomainConfig, ClassMetrics, contributions,
  PrivacyMetric, PrivacyRanking) and the abstract PIIDetector strategy for the Domain-Adjusted
  Privacy Detection metric (001-privacy-metric, T001-T005).

- PIIDetector is a BaseModel+ABC so domain_fit/regulatory_fit are validated at construction (FR-005)
  while predict/supported_classes stay abstract. - *_100 fields and interpretation are recomputed in
  the model validator so they cannot drift; field names mirror the sandbox JSON for panel
  compatibility. - Declare privacy-presidio / privacy-huggingface extras (FR-017) and enable the
  pydantic mypy plugin to type-check the models without suppressions.


## v1.0.0-b.3 (2026-06-02)

### Documentation

- **role-adherence**: Add mdx docs and aws-lambda example
  ([`0bed671`](https://github.com/gaussia-labs/pygaussia/commit/0bed671ffdac884072fbbc8ec606aacdb3d8f32a))

- Add docs/metrics/role-adherence.mdx following the full docs template - Add
  examples/role_adherence/aws-lambda/ with handler, run, Dockerfile, README and deploy scripts -
  Register role-adherence optional dependency in pyproject.toml

### Features

- **metrics**: Add role adherence metric
  ([`590f383`](https://github.com/gaussia-labs/pygaussia/commit/590f383914751449d6ff0ab24c8be311679ffff5))

Implements RoleAdherence(R, T) = (1/n) Σᵢ adhere(tᵢ, T<i, R) from the Gaussia role adherence paper.
  Evaluates per-turn role compliance using an LLM judge with full conversation history as context,
  without ground truth.

- Add RoleAdherence metric with LLMJudgeStrategy (binary + continuous modes) - Add RoleAdherenceTurn
  / RoleAdherenceMetric output schemas - Add RoleAdherenceJudgeOutput to llm/schemas.py - Add binary
  and continuous system prompts for the role adherence judge - Fix judge._check_regex: escape JSON
  schema braces for ChatPromptTemplate - Fix judge._extract_json: fallback bare-JSON extraction +
  comma repair - Add chatbot_role optional field to Dataset schema - Add 25 unit tests covering
  batch, binary/continuous, strict/threshold modes - Add Jupyter notebook example with FinTrack
  dataset (2 sessions)

- **role-adherence**: Structured-output fallback when provider lacks logprobs
  ([`b79c586`](https://github.com/gaussia-labs/pygaussia/commit/b79c586397337d77e06ff6c679ddbdc1995f1f65))

Adds StructuredOutputJudgeStrategy and an optional fallback on LLMJudgeStrategy: when the provider
  does not expose logprobs, emit a warning and degrade to structured-output scoring instead of
  raising. Addresses the #8 review request for a logprobs/structured-output choice.

### Refactoring

- **judge**: Add logprob-based scoring path
  ([`2bcf2fa`](https://github.com/gaussia-labs/pygaussia/commit/2bcf2fa66599d0a5a279f2b1901cb4e7314aaa37))

Add Judge.check_logprob_binary() implementing P(YES)/(P(YES)+P(NO)) scoring via first-token logprobs
  with log-sum-exp aggregation across surface-form variants.

- Provider capability registry: raise LogprobsNotSupportedError for providers known not to expose
  logprobs (Anthropic, Gemini, Bedrock). No silent fallback to text-based scoring. - Raise
  LogprobsExtractionError when neither positive nor negative tokens appear in top_logprobs. -
  temperature exposed as parameter (default 1.0 per paper, None to inherit the model's own config).
  - No changes to existing Judge.check() path; no metric migration.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>

- **llm**: Replace logprob provider allowlist with try/except on invocation
  ([`92b0774`](https://github.com/gaussia-labs/pygaussia/commit/92b0774e6276b076ebbadfd1df846cdda125ea74))

- **role-adherence**: Use logprob-based judge scoring
  ([`565be17`](https://github.com/gaussia-labs/pygaussia/commit/565be17768c0a826bfdabae1c93f5cdaaa28520d))

Migrates RoleAdherence to consume Judge.check_logprob_binary() from PR A. Replaces the previous
  text-based judge call (model returns a JSON score plus textual reason) with a calibrated [0, 1]
  score derived from the first-token YES/NO logprobs.

Changes: - LLMJudgeStrategy: drop `binary` / `use_structured_output` / `strict` / JSON-clause
  parameters. Expose `temperature` (default 1.0 per paper) and `top_logprobs` (default 10) —
  forwarded to Judge.check_logprob_binary(). - ScoringStrategy.score() returns float (no reason).
  The ABC is preserved to allow future deterministic strategies (paper evaluated several; out of
  scope for this PR). - Drop `include_reason` from RoleAdherence and `reason` from RoleAdherenceTurn
  / RoleAdherenceJudgeOutput. The logprob path does not produce reasoning; a second model call would
  be required. - Replace `role_adherence_binary_system_prompt` and
  `role_adherence_continuous_system_prompt` with a single `role_adherence_judge_system_prompt`
  (YES/NO). - Update tests, mdx docs, aws-lambda example and Jupyter notebook to reflect the new API
  and the provider-compatibility constraint (Anthropic/Gemini/Bedrock unsupported).

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>


## v1.0.0-b.2 (2026-05-13)

### Bug Fixes

- **evalhub**: Satisfy release type checks
  ([`e7582af`](https://github.com/gaussia-labs/pygaussia/commit/e7582afbbdd54052c64b59570e519fae725a4cbd))

- **guardians**: Address PR review — runtime bugs and schema consistency
  ([`c42fe90`](https://github.com/gaussia-labs/pygaussia/commit/c42fe90b668a55bbec605bfac4bacd34552bf015))

- HuggingFaceGuardianProvider: instantiate tokenizer via AutoTokenizer.from_pretrained(model) in
  __init__ instead of passing None; tokenizer was used in _parse_output and _get_probabilities,
  causing AttributeError at runtime - HuggingFaceGuardianProvider.infer: replace self.model.device
  with next(model.parameters()).device; self.model is a str so .device would raise AttributeError at
  runtime - GuardianLLMConfig.overrides: change mutable dict default {} to
  Field(default_factory=dict) for consistency with project Pydantic patterns -
  OptimizationResult.history, MIPROv2Result.demos/trials: change mutable list defaults [] to
  Field(default_factory=list) for same reason - test_toxicity: add missing context= argument to two
  batch() call sites to match updated Gaussia.batch() signature - Add test_huggingface_provider.py
  covering tokenizer initialization and device resolution in infer()

- **tests**: Assign lazy-loaded property to _ to satisfy ruff B018
  ([`1a99bcf`](https://github.com/gaussia-labs/pygaussia/commit/1a99bcf94dc24069e9ec1a80f853741e78201885))

- **types**: Eliminate all type: ignore comments and fix root causes
  ([`fc4a1b0`](https://github.com/gaussia-labs/pygaussia/commit/fc4a1b07a8c767da229ae07c303cfba35c77e33b))

Replace all 25 occurrences of # type: ignore across the codebase with proper type fixes:

- pyproject.toml: add follow_imports = skip for torch, transformers, langchain and langchain_core to
  silence incomplete third-party stubs without per-line suppressions - schemas/bias.py: correct
  tokenizer parameter from AutoTokenizer to PreTrainedTokenizerBase in LLMGuardianProvider -
  guardians/__init__.py: annotate self.tokenizer as PreTrainedTokenizerBase in IBMGranite and
  LLamaGuard; remove all arg-type suppressions - embedders/qwen.py, rerankers/qwen.py: lazy-init
  fields typed as PreTrainedTokenizerBase | None and PreTrainedModel | None with assert is not None
  guards in properties - llm/judge.py, guardians/llms/providers.py: annotate json.loads and
  response.json() return values as dict[str, Any] to resolve no-any-return -
  statistical/frequentist.py: use isinstance(v, (int, float)) inline to narrow float | dict[str,
  Any] union without suppression - metrics/agentic.py, metrics/toxicity.py: assert isinstance before
  indexing into float | dict[str, Any] in Bayesian code paths - metrics/toxicity.py: fix
  score_cluster key type to dict[int, float], use GroupProfiling.model_validate() instead of passing
  raw dict - prompt_optimizer/base.py: use isinstance-filtered list comprehension to narrow Dataset
  | StreamedBatch union - mipro/mipro.py: fix _collect_examples return type from object to Batch -
  schemas/generators.py, gepa/gepa.py, mipro/proposer.py, llm/judge.py: remove stale suppressions
  made redundant by follow_imports = skip

Add 38 targeted tests verifying runtime correctness of all changes: -
  tests/guardians/test_ibm_granite.py: tokenizer loading, safe/unsafe token configuration,
  is_biased() return values and prompt structure - tests/guardians/test_llama_guard.py:
  chat_completions flag, content list format, categories construction, is_biased() return values -
  tests/embedders/test_qwen_embedder.py: lazy init, caching, eval() call -
  tests/rerankers/test_qwen_reranker.py: same pattern as embedder

mypy: Success — no issues found in 88 source files

pytest: 441 passed, 83.93% coverage

- **types**: Resolve 107 mypy errors and remove ignore_errors suppression
  ([`44b3ba0`](https://github.com/gaussia-labs/pygaussia/commit/44b3ba0b7b4f26852e98c288123a47a52b1a8851))

Resolves gaussia-labs/pygaussia#1.

Remove the blanket `ignore_errors = true` overrides for 16 modules from `pyproject.toml` and fix
  each underlying type error:

Group A — missing stubs for optional dependencies: - `rerankers/qwen.py`, `embedders/qwen.py`: add
  `# type: ignore[import-not-found]` for torch imports; annotate lazy-init properties with proper `T
  | None` types - `metrics/humanity.py`: mark scipy import as untyped

Group B — `batch()` signature mismatch with base class: - `metrics/toxicity.py`: reorder params to
  match `(session_id, context, assistant_id, batch, language)` - `metrics/bias.py`: fix `language`
  default from `str = "en"` to `str | None = "english"`

Group C — FrequentistMode and BayesianMode return types too narrow: - `statistical/frequentist.py`,
  `statistical/bayesian.py`: widen all method return type declarations to `float | dict[str, Any]`
  matching the base class; switch dict parameters to `Mapping` for covariance -
  `statistical/base.py`: update abstract method signatures to use `Mapping` instead of `dict` so
  subclasses can accept narrower callers

Group D — Agentic.run() override with incompatible signature: - `metrics/agentic.py`: remove `k` as
  a positional param, thread via `**kwargs` instead; add proper type annotations for local variables

Group E — LangChain / attr-defined errors: - `llm/judge.py`: add `# type: ignore[no-any-return]` on
  `json.loads` - `guardians/llms/providers.py`: fix `super().__init__()` positional arg order;
  annotate return types; add targeted ignores for torch attrs - `prompt_optimizer/mipro/mipro.py`:
  remove stale union-attr ignores

Group F — BaseContextLoader.load() signature mismatch: - `schemas/generators.py`: widen
  `load(source: str)` to accept `str | list[str]` matching the concrete implementation

Remaining targeted fixes: - `metrics/best_of.py`: fix `result_reasoning` type from `str | None` to
  `dict | None` matching `BestOfContest.reasoning` - `metrics/humanity.py`: add `defaultdict` type
  annotation; guard `None` language with fallback - `metrics/toxicity.py`: use `np.ndarray` for
  accumulated embeddings; add ignores for numpy integer subclass check - `metrics/regulatory.py`,
  `metrics/vision.py`: targeted fixes - `prompt_optimizer/schemas.py`: make `MIPROv2Result` extend
  `OptimizationResult` (LSP compliance); rename `trials_run` to `iterations_run`; update test
  accordingly - `guardians/__init__.py`: remove stale type: ignore comments

Pin Python to 3.13 via `.python-version` to avoid pydantic v1 incompatibility with Python 3.14.

`uv run mypy src/gaussia` now reports: Success: no issues found in 88 source files.

### Chores

- Remove spec plan from tracked files
  ([`713a8a7`](https://github.com/gaussia-labs/pygaussia/commit/713a8a76c726a597859932321ae87b2a94aca9bb))

### Documentation

- Add PyPI badges to README
  ([`83426ea`](https://github.com/gaussia-labs/pygaussia/commit/83426eac5a227261eed418062d3ba54eaa4c037c))

- Add usage examples for all metrics and deployment targets
  ([`b0d08da`](https://github.com/gaussia-labs/pygaussia/commit/b0d08daad035cbda61ee671f0f1df233633e2bf4))

- Update trials_run references to iterations_run
  ([`a83e1a7`](https://github.com/gaussia-labs/pygaussia/commit/a83e1a76976c717cec4746aa55ffd109b5d00a6c))

Follow-up to the MIPROv2Result schema change in the previous commit. The `trials_run` field was
  renamed to `iterations_run` to align with the `OptimizationResult` base class. Update all
  references:

- examples/prompt_optimizer/mipro/jupyter/mipro.ipynb: result.trials_run → result.iterations_run -
  tests/prompt_optimizer/test_mipro.py: rename test method accordingly

### Features

- **evalhub**: Add built-in provider adapter
  ([`469cf9a`](https://github.com/gaussia-labs/pygaussia/commit/469cf9a053c4a590a7c905a6f14d727299a5a815))

- **guardians**: Add provider overrides support and fix null content crash
  ([`869ec57`](https://github.com/gaussia-labs/pygaussia/commit/869ec575d40504ec61a7caa23c101a55edfc6aa4))

Resolves gaussia-labs/pygaussia#2.

- Add `overrides: dict[str, Any] = {}` field to `GuardianLLMConfig` so callers can pass extra HTTP
  body fields (e.g. OpenRouter provider routing, transforms) without subclassing - Thread
  `overrides` through `IBMGranite` and `LLamaGuard` constructors into the underlying
  `LLMGuardianProvider` instance - Spread `**self._overrides` into both `_with_chat_completions` and
  `_with_completions` request bodies in `OpenAIGuardianProvider` - Guard against null message
  content in `_parse_guardian_response`: when `choice["message"]["content"]` is `None` return
  `(False, 1.0)` instead of crashing with a `TypeError`


## v1.0.0-b.1 (2026-04-09)


## v1.1.0 (2026-08-21)

### Build System

- **roastme**: Declare the extras, and let the gates read the subsystem
  ([`e27796d`](https://github.com/gaussia-labs/pygaussia/commit/e27796d0fb8bc4c3135f5a36ab79698dadab274f))

Three changes, all of them about the new code being seen correctly rather than about what it does.

The `roastme` and `roastme-rl` extras. Deliberately outside `metrics` and `all`: the three
  corpus-reading engines want an embedder and a graph library, and only the policy-gradient update
  step wants the training stack.

`ruff` was linting against py313 while the package declares 3.11. At py313 it asked for PEP 695
  generics, which are a *parse* error before 3.12 — code that `mypy --python 3.11` in CI cannot
  read, and that no local gate would catch.

`mypy` gets the pydantic plugin, so a list of a Batch subclass stops reading as an incompatible
  argument, plus the third-party modules the subsystem imports: networkx, peft and accelerate as
  missing stubs, and torch and transformers as skipped, since their annotations resolve to Any and
  `warn_return_any` then fires at every boundary that returns a Tensor.

### Features

- **roastme**: The Roast Me adversarial evaluation subsystem
  ([`e4989f7`](https://github.com/gaussia-labs/pygaussia/commit/e4989f7bf99ccdc2d9f8f84b03b20038c5ef38bb))

Profile an assistant's weaknesses from tagged adversarial probes, then search for the categories of
  realistic question that break it reproducibly. A generator subsystem, not a metric: nothing
  subclasses Gaussia and nothing is registered in gaussia.generators. What enters the metric
  pipeline is the Roast Dataset it emits.

What lands here:

- the eleven interfaces in gaussia.core, of which nine ship a reference implementation, and the
  schemas in gaussia.schemas.roastme; - the Probe Library with its five engines, three of which read
  a corpus and sit behind the roastme extra, while the grounded one and the two model-driven
  collaborators need only the user's model; - the Profiler, the Exploiter with threshold resolution,
  both category searches and the shipped logprob grader; - the docs page, the four Claude Code
  skills, the catalogue schema examples, the two notebooks and the specification.

Two pieces here are not roastme's own and are carried because roastme cannot import without them:
  gaussia.llm.structured, which its three model-driven components use to bind a schema, and
  chatbot_role on Dataset, an optional field that arrived with role adherence and that a roastme
  test asserts is left unset. Both are additive and change no existing behaviour.

Neither extra is part of gaussia[metrics] or gaussia[all], so whoever only profiles pays for neither
  training nor retrieval.


## v1.0.0 (2026-04-09)

### Bug Fixes

- Resolve mypy errors and suppress pre-existing type issues
  ([`1da8b78`](https://github.com/gaussia-labs/pygaussia/commit/1da8b7881edcb6bcf0ed5f544205abc013d98036))

- **ci**: Install all extras for test dependencies
  ([`5ab32cf`](https://github.com/gaussia-labs/pygaussia/commit/5ab32cf9b647653c6e21dd1a7189d2d1e6238061))

- **ci**: Pin Python 3.13 in release workflow
  ([`08ca47d`](https://github.com/gaussia-labs/pygaussia/commit/08ca47df647f8aeb786f3e4a30f09c0a6c147e10))

- **ci**: Use master branch in docs sync workflow trigger
  ([`88b2bc4`](https://github.com/gaussia-labs/pygaussia/commit/88b2bc41b955c519735a3b4a2fab2df1ef73ef1d))

- **ci**: Use python -m build for semantic-release container
  ([`8a1894e`](https://github.com/gaussia-labs/pygaussia/commit/8a1894ed3cf99d0b97ed1cf56d8c73373423f814))

- **core**: Export __version__ in __all__
  ([`a8fcb94`](https://github.com/gaussia-labs/pygaussia/commit/a8fcb9422b7922d7838f2435fb1be0b0a1ae8fa3))

### Chores

- Remove metric-creator skill
  ([`9d5fc72`](https://github.com/gaussia-labs/pygaussia/commit/9d5fc72e79fcd73b6315ae3a32192d968be6aefa))

### Code Style

- **core**: Simplify module docstring
  ([`77778f7`](https://github.com/gaussia-labs/pygaussia/commit/77778f7caf236d195fd05e298342925fb7553ec1))

- **docs**: Remove trailing newline from docs.json
  ([`3e0fd8a`](https://github.com/gaussia-labs/pygaussia/commit/3e0fd8ae350c7afc6a786c694572a8f6408086ae))

### Continuous Integration

- Add pyproject.toml to release trigger paths
  ([`7e7871d`](https://github.com/gaussia-labs/pygaussia/commit/7e7871df9bc97d61d7382f4cdd0653c31af35f70))

- Add release workflow and fix semantic-release config
  ([`ba088ae`](https://github.com/gaussia-labs/pygaussia/commit/ba088aeafdac03fcc398d7e3e699c539634c0cf1))

- Restrict release trigger to source code changes only
  ([`3f9c7e5`](https://github.com/gaussia-labs/pygaussia/commit/3f9c7e543f8673b29a84c0ffed6defe37e02c8e3))

- Trigger release workflow on workflow file changes
  ([`5c35881`](https://github.com/gaussia-labs/pygaussia/commit/5c358818c177de1bcd1b49da5f3cf9d46a4bc3f2))

- Use commit short SHA in docs sync branch name
  ([`e016552`](https://github.com/gaussia-labs/pygaussia/commit/e01655232c9f28da18c90f4464256b81f2f4150f))

### Documentation

- Add mintlify documentation and sync workflow
  ([`e000077`](https://github.com/gaussia-labs/pygaussia/commit/e0000772d342452518800c44980c6ed3ee156521))

- Add MIT license text
  ([`e8b0307`](https://github.com/gaussia-labs/pygaussia/commit/e8b0307fbb363a5b093b37699229ba07b3b1f0b1))

- Add README with metrics overview and usage examples
  ([`622b2b6`](https://github.com/gaussia-labs/pygaussia/commit/622b2b67bae131050b89d1471a71c9489aa0101b))

- Expand metric guides and add metrics overview page
  ([`6702c2b`](https://github.com/gaussia-labs/pygaussia/commit/6702c2b43e620c042b900f74d0719740786bb7da))

- Update SDK display name
  ([`12dac8c`](https://github.com/gaussia-labs/pygaussia/commit/12dac8c028334e7b76f0fb179c0ea99bef25fd40))

### Features

- Adopt paper-driven SDD workflow
  ([`19fe757`](https://github.com/gaussia-labs/pygaussia/commit/19fe75786ce4535794dcb366f9b92e0ae67f37c7))

Add SDK-specific constitution extension, CONTRIBUTING guide documenting the paper-to-code lifecycle,
  and update CLAUDE.md to reference the shared speckit skill from gaussia-labs/skills.

- Initialize pygaussia from fair-forge migration
  ([`371d6ca`](https://github.com/gaussia-labs/pygaussia/commit/371d6cad9d5b574f50f4eecdd35f871fca00b086))

### Refactoring

- Rename package from pygaussia to gaussia
  ([`1d7e271`](https://github.com/gaussia-labs/pygaussia/commit/1d7e271b65fa0a0de27d11cddc7830f3b25d73d3))
