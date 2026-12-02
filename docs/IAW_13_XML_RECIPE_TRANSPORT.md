# IAW-13a — Complete XML collection recipe transport

The C5 UI previously refused any submitted recipe above 1,000,000 characters,
even after the underlying recipe catalog and materialization limits were removed.
The C5 view now parses the complete JSON and retains the object, source checksum,
recipe reconstruction, and explicit write-confirmation checks.

C2/C3/C4/C5 collection POST requests use a request-local form memory and part
budget of the platform-representable maximum instead of the framework defaults.
The policy does not change the Flask application's total request-body policy,
other routes, or reverse-proxy settings. Deployments can still impose their own
request-body limits; those need separate inspection. This is not a streaming
transport and large forms remain constrained by real machine resources.

The regression covers an oversized valid recipe, non-writing preview, explicit
confirmation, complete export, source-change rejection and host body-policy
preservation. This targeted correction does not close the wider IAW-13 limit
inventory or the deferred PAH_Shared graph loading work.
