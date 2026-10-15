"""
Backend de último recurso: la app web de Gemini, por cookie de sesión.

Existe para un caso concreto y medido: cuando la ruta de imagen se queda sin
nada. `gemini-3.1-flash-image` por OAuth de antigravity choca contra un tope
SEMANAL (medido: 429 con reset a ~116 h), y `gpt-image-2` depende de que la
suscripción Codex Plus siga viva. Si las dos caen, sin esto la ruta de imagen
no tiene fondo.

Va **último en la cadena** y no por preferencia estética. Tres razones medidas:

  * **Fidelidad menor.** Editando la misma foto de producto, `gpt-image-2`
    conservó la taza original; esta vía la reinterpretó —asa distinta,
    proporción más alta—. Para un catálogo eso es el fallo que no se puede
    tener: el cliente compra lo que ve.
  * **Es ingeniería inversa.** No hay contrato de API. Cuando Google cambie la
    app web, esto se rompe sin aviso y sin changelog.
  * **La credencial es una cookie de sesión de una cuenta de Google**, no una
    API key revocable. Si algo sale mal, el alcance es la cuenta entera.

Sobre la licencia: `gemini_webapi` es AGPL-3.0. Por eso es una dependencia
OPCIONAL (`pip install -e ".[geminiweb]"`) y el import es perezoso — sin
instalarla, este backend no existe y las cadenas siguen igual. Para uso privado
en red local no dispara obligaciones; si algún día el gateway se distribuye o se
expone a terceros, hay que revisarlo.
"""

from __future__ import annotations

import asyncio
import re
from contextlib import asynccontextmanager
from typing import Any

import structlog

from src.modules.backends.base import BackendCapabilityError
from src.modules.providers.cliproxy.errors import (
    CliproxyRetryableError,
    CliproxyTransportError,
)
from src.modules.providers.cliproxy.families import Family
from src.modules.providers.cliproxy.translate import (
    ORIGIN_GENERATED,
    ORIGIN_WEB,
    EmbeddingResult,
    ImageOrigin,
    InputImage,
    LLMResult,
    Message,
)
from src.modules.routing.breaker import SCOPE_GENERATION

log = structlog.get_logger(__name__)

# Modelo único: la app web no expone ids. El nombre es una etiqueta para las
# cadenas y las trazas, no algo que viaje al upstream.
MODEL_ID = "nano-banana-web"
# Cómo aparece en las cadenas de `routing.yaml`, con el prefijo de backend. El
# breaker indexa por ese id, así que el monitor lo necesita para cerrar el
# circuito cuando la sesión vuelve.
CHAIN_MODEL_ID = "geminiweb/nano-banana-web"

# Cuánto se saca de la cadena cuando la cookie deja de autenticar.
#
# Largo a propósito: esto NO se cura solo. Hace falta que una persona abra el
# navegador. Reintentar mientras tanto no sólo pierde tiempo — cada intento abre
# una sesión nueva contra Google, y ese churn es lo que invalidó la cuenta la
# primera vez. El circuito lo cierra el monitor en cuanto detecta que volvió,
# así que este número es un techo, no una espera obligatoria.
AUTH_FAILURE_COOLDOWN_S = 6 * 3600


class GeminiWebBackend:
    """Adaptador de la app web de Gemini al protocolo `Backend`.

    El cliente se crea perezosamente y se reutiliza: `init()` hace una llamada
    de red y rehacerla en cada petición sería pagar un round-trip de más.
    """

    def __init__(
        self,
        *,
        secure_1psid: str,
        secure_1psidts: str,
        timeout_s: float = 300.0,
        cookie_cache_dir: str | None = None,
        guest_fallback: bool = True,
    ) -> None:
        self._psid = secure_1psid
        self._psidts = secure_1psidts
        self._timeout = timeout_s
        self._client: Any = None
        # Una llamada a la vez contra la app web. El cliente es UNO compartido, y
        # cuando a la librería se le vence la espera de una respuesta (stream
        # cortado por Google + 120 s consultando el historial) hace `close()` de
        # ESE cliente: mata los streams de las otras búsquedas en curso, que se
        # vencen a su vez y vuelven a cerrar. Medido el 2026-10-07: una búsqueda
        # sola tarda 10 s; tres en paralelo entraron en esa cascada, ninguna
        # recuperación funcionó y las respuestas se fueron a 200-300 s. En fila,
        # cada una espera a la anterior pero ninguna rompe a otra.
        self._lock = asyncio.Lock()
        # Segundo cliente, SIN cuenta, sólo para buscar fotos de la web. Desde el
        # 2026-10-12 (app nueva, modelo "4 Argon") la cuenta logueada contesta
        # "solo soy un modelo de lenguaje" en vez de mostrar fotos, pero la app
        # sin sesión sigue buscándolas: medido el 2026-10-14, 5/5 productos del
        # catálogo con foto real en 5-9 s, contra ~1 de 4 con la cuenta. Va en su
        # propia fila: es otra sesión y no puede romper los streams de la otra.
        self._guest: Any = None
        self._guest_lock = asyncio.Lock()
        self._guest_fallback = guest_fallback

        # La librería guarda las cookies YA ROTADAS en un caché, y por defecto lo
        # pone en /tmp — que systemd-tmpfiles vacía en cada arranque. El efecto
        # es un ciclo que mata la sesión sola: al reiniciar la máquina se pierden
        # las cookies frescas y se vuelve a la semilla del `.env`, que para
        # entonces lleva días envejeciendo. Se mueve a un sitio persistente.
        if cookie_cache_dir:
            import os
            from pathlib import Path

            Path(cookie_cache_dir).mkdir(parents=True, exist_ok=True)
            Path(cookie_cache_dir).chmod(0o700)  # son credenciales
            os.environ["GEMINI_COOKIE_PATH"] = cookie_cache_dir

    @property
    def name(self) -> str:
        return "gemini_web"

    async def family_of(self, model: str) -> Family:
        return Family.GOOGLE

    async def models(self, **_: Any) -> list[dict[str, Any]]:
        """Un solo modelo: la app web no expone un catálogo.

        Se anuncia con el prefijo de backend porque así es como lo nombran las
        cadenas, y es el id con el que el prober lo guarda en el mapa. Sin esto
        el backend no existe para los tiers y `fast`/`cheap` no pueden elegirlo.
        """
        return [{"id": CHAIN_MODEL_ID, "owned_by": "gemini_web"}]

    async def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from gemini_webapi import GeminiClient
        except ImportError as exc:
            # Dependencia opcional ausente: es un candidato inservible, no un
            # fallo de la petición. El routing debe pasar al siguiente.
            raise BackendCapabilityError(
                "gemini_webapi no está instalado; "
                'instalar con `pip install -e ".[geminiweb]"` o quitar '
                "geminiweb/ de las cadenas"
            ) from exc

        client = GeminiClient(self._psid, self._psidts)
        try:
            await client.init(timeout=self._timeout)
        except Exception as exc:  # noqa: BLE001 — la librería no tipa sus fallos
            # Cookie vencida o rotada: se reporta como reintentable porque un
            # refresco de sesión lo arregla sin tocar la petición.
            raise CliproxyTransportError(
                f"no se pudo iniciar sesión en la app web de Gemini: {str(exc)[:200]}"
            ) from exc

        # `init()` NO levanta con cookies inválidas — medido, y de la peor forma:
        # con dos cookies basura devolvió éxito. La librería intenta, en orden,
        # su caché en disco, las cookies dadas, y por último las del navegador
        # local; cualquiera de las otras dos puede tapar que las nuestras ya no
        # sirven. Con eso, un chequeo de sesión daría "viva" para siempre y el
        # aviso de expiración no llegaría nunca.
        #
        # `access_token` es el discriminante: sin sesión autenticada queda vacío.
        if not client.access_token:
            await _quiet_close(client)
            raise CliproxyTransportError(
                "la cookie de la app web de Gemini no autentica "
                "(sesión expirada o revocada): correr `python scripts/gemini_web_login.py`",
                retry_after_s=AUTH_FAILURE_COOLDOWN_S,
            )

        self._client = client
        return client

    async def _ensure_guest(self) -> Any:
        """Cliente de la app web SIN cuenta. Nunca con la sesión de la persona.

        Sin cookies, la librería no va directo a invitado: prueba antes el caché
        más reciente del directorio (que es el de la cuenta) y las cookies de los
        navegadores locales, y sólo al final cae en invitado. Durante este `init`,
        y sólo durante él, se le da un caché vacío y ningún navegador. Después se
        COMPRUEBA: si igual quedó autenticada, se descarta. Usar la cuenta acá
        sería repetir justo lo que está fallando, y mezclar sus sesiones.
        """
        if self._guest is not None:
            return self._guest
        try:
            import importlib
            import tempfile
            from pathlib import Path

            from gemini_webapi import GeminiClient

            # Por `importlib` y no `from gemini_webapi.utils import get_access_token`:
            # el paquete reexporta la FUNCIÓN con el mismo nombre y tapa al módulo,
            # así que el parche de abajo no tendría ningún efecto.
            gat = importlib.import_module("gemini_webapi.utils.get_access_token")
        except ImportError as exc:
            raise BackendCapabilityError("gemini_webapi no está instalado") from exc

        client = GeminiClient()
        originales = (gat.load_browser_cookies, gat._get_cookie_cache_dir)
        try:
            with tempfile.TemporaryDirectory(prefix="proxima-geminiweb-guest-") as vacio:
                gat.load_browser_cookies = lambda *a, **k: {}
                gat._get_cookie_cache_dir = lambda *a, **k: Path(vacio)
                try:
                    await client.init(timeout=self._timeout, auto_refresh=False)
                finally:
                    gat.load_browser_cookies, gat._get_cookie_cache_dir = originales
        except Exception as exc:  # noqa: BLE001 — la librería no tipa sus fallos
            raise CliproxyTransportError(
                f"no se pudo abrir la app web de Gemini sin cuenta: {str(exc)[:200]}"
            ) from exc

        status = getattr(getattr(client, "account_status", None), "name", None)
        if status == _STATUS_OK:
            await _quiet_close(client)
            raise BackendCapabilityError(
                "el cliente sin cuenta quedó autenticado con una cuenta; no se usa"
            )
        self._guest = client
        return client

    async def _generate_guest(self, prompt: str) -> Any:
        async with self._guest_lock:
            client = await self._ensure_guest()
            try:
                return await client.generate_content(prompt)
            except Exception as exc:  # noqa: BLE001
                # Un cliente que falló a mitad puede quedar cerrado por la propia
                # librería: se descarta y la próxima vez se abre otro.
                self._guest = None
                await _quiet_close(client)
                raise CliproxyRetryableError(
                    f"app web de Gemini (sin cuenta): {str(exc)[:200]}", status_code=503
                ) from exc

    async def _generate(self, prompt: str, *, files: list[str] | None = None) -> Any:
        async with self._lock:
            return await self._generate_unlocked(prompt, files=files)

    async def _generate_unlocked(self, prompt: str, *, files: list[str] | None = None) -> Any:
        client = await self._ensure_client()
        try:
            return await client.generate_content(prompt, files=files or [])
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            # La app web limita por ráfaga sin devolver un status HTTP claro.
            # Se clasifica como reintentable para que el breaker lo trate como
            # saturación y no como un modelo muerto.
            raise CliproxyRetryableError(
                f"app web de Gemini: {msg[:200]}", status_code=503
            ) from exc

    # ── Capacidades ───────────────────────────────────────────────────────────

    async def chat(
        self,
        messages: list[Message],
        *,
        model: str = MODEL_ID,
        max_tokens: int = 4096,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> LLMResult:
        """Chat plano. Sin `tools` ni `response_format`: la app web no los tiene.

        Se declaran en la firma porque el protocolo los exige, y se ignoran a
        propósito. Si el cliente pidió function calling o salida estructurada,
        este backend no puede cumplirlo y hay que decirlo — no devolver texto
        suelto y dejar que el guard lo descubra.
        """
        if tools or response_format:
            raise BackendCapabilityError(
                "la app web de Gemini no soporta tools ni salida estructurada; "
                "el routing debe probar otro candidato"
            )
        prompt = "\n\n".join(
            str(m.get("content") or "") for m in messages if m.get("role") != "system"
        )
        response = await self._generate(prompt)
        return LLMResult(text=response.text or "", model=model)

    async def search(
        self, messages: list[Message], *, model: str = MODEL_ID, max_tokens: int = 4096
    ) -> LLMResult:
        raise BackendCapabilityError(
            "la app web de Gemini no expone las fuentes del websearch de forma "
            "utilizable; el routing debe probar otro candidato"
        )

    async def image(
        self,
        prompt: str,
        *,
        model: str = MODEL_ID,
        size: str | None = None,
        quality: str | None = None,
    ) -> LLMResult:
        """Genera. `size` y `quality` se ignoran: la app web no los acepta.

        Si la cuenta contesta sólo texto —y no es el aviso de cuota diaria, que
        tiene su propio tratamiento—, se repite UNA vez sin cuenta. Es lo que
        recupera la búsqueda de fotos reales desde el 2026-10-12. Sin cuenta no
        se genera, así que lo que vuelva por ahí son fotos de la web, con su
        procedencia; si el cliente no las aceptó, el router las rechaza igual.
        """
        response = await self._generate(prompt)
        uris, origins = await _as_data_uris(response)
        if not uris and self._guest_fallback and not _is_daily_quota(response):
            try:
                guest = await self._generate_guest(prompt)
            except (CliproxyRetryableError, CliproxyTransportError, BackendCapabilityError) as exc:
                log.warning("gemini_web.guest_fallback_failed", error=str(exc)[:200])
            else:
                guest_uris, guest_origins = await _as_data_uris(guest)
                log.info("gemini_web.guest_fallback", imagenes=len(guest_uris))
                if guest_uris:
                    response, uris, origins = guest, guest_uris, guest_origins
        return LLMResult(
            text="",
            model=model,
            images=_require_images(response, uris),
            image_origins=origins,
        )

    async def image_edit(
        self,
        prompt: str,
        *,
        images: list[InputImage],
        model: str = MODEL_ID,
        size: str | None = None,
        quality: str | None = None,
    ) -> LLMResult:
        """Edita desde una foto. La librería sube archivos, no bytes en memoria,
        así que las imágenes se escriben a un temporal que se borra al salir."""
        if not images:
            raise BackendCapabilityError("image_edit necesita al menos una imagen de entrada")
        async with _as_temp_files(images) as paths:
            response = await self._generate(prompt, files=paths)
        uris, origins = await _as_data_uris(response)
        return LLMResult(
            text="",
            model=model,
            images=_require_images(response, uris),
            image_origins=origins,
        )

    async def embed(self, texts: list[str], *, model: str = MODEL_ID) -> EmbeddingResult:
        raise BackendCapabilityError(
            "la app web de Gemini no expone embeddings; el routing debe probar otro candidato"
        )

    @asynccontextmanager
    async def stream_chat(
        self,
        messages: list[Message],
        *,
        model: str = MODEL_ID,
        max_tokens: int = 4096,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ):
        raise BackendCapabilityError(
            "la app web de Gemini no hace streaming; el routing debe probar otro candidato"
        )
        yield  # pragma: no cover — inalcanzable, pero hace de esto un generador

    async def check_session(self) -> tuple[bool, str]:
        """¿Sigue viva la cookie? `(viva, detalle)`.

        **Reutiliza el cliente vivo a propósito.** La primera versión forzaba uno
        nuevo en cada chequeo —para que un cliente viejo no diera por buena una
        sesión muerta— y eso resultó ser el error: cada `init()` abre una sesión
        autenticada distinta contra Google. Medido en el caché de la librería,
        un rato de pruebas dejó **11 sesiones en hora y media** con la misma
        cuenta desde un servidor, y la cuenta terminó invalidada. La sonda que
        vigilaba la sesión la estaba matando.

        La detección se hace sin sesión nueva: `_fetch_user_status()` refresca
        `account_status` sobre el cliente que ya existe. Sólo se crea uno si no
        hay ninguno.
        """
        if self._client is not None:
            refresh = getattr(self._client, "_fetch_user_status", None)
            if refresh is not None:
                try:
                    await refresh()
                except Exception as exc:  # noqa: BLE001
                    return False, f"no se pudo comprobar el estado: {str(exc)[:200]}"
            return _judge(self._client)

        try:
            await self._ensure_client()
        except BackendCapabilityError as exc:
            # Falta la dependencia opcional: no es que la sesión esté muerta, es
            # que este backend no está instalado. Distinguirlo importa — avisar
            # "expiró la cookie" cuando falta un `pip install` manda a la persona
            # a arreglar lo que no está roto.
            return False, f"backend no disponible: {exc}"
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)[:300]
        return True, "sesión válida"

    async def aclose(self) -> None:
        if self._client is not None:
            await _quiet_close(self._client)
            self._client = None
        if self._guest is not None:
            await _quiet_close(self._guest)
            self._guest = None


# ── Interno ───────────────────────────────────────────────────────────────────


# Lo único que significa "la sesión sirve". Todo lo demás —UNAUTHENTICATED,
# ACCOUNT_REJECTED, TOS_PENDING…— es un motivo distinto para no poder trabajar,
# y ninguno se arregla reintentando.
_STATUS_OK = "AVAILABLE"


def _judge(client: Any) -> tuple[bool, str]:
    """Decide si la sesión sirve, mirando lo que SÍ se refresca.

    `access_token` no vale para esto y esa es la trampa: se llena en el `init()`
    inicial y **no se limpia** cuando Google invalida la sesión después. Medido:
    el monitor encadenó 30 chequeos "ok" sobre una sesión ya muerta, porque
    reutilizaba el cliente vivo y le miraba el token.

    `account_status` sí lo actualiza `_fetch_user_status()`, así que es el que
    decide. El token queda como respaldo para el caso en que no haya estado —
    una versión de la librería que no lo exponga.
    """
    status = getattr(client, "account_status", None)
    if status is not None:
        nombre = getattr(status, "name", str(status))
        if nombre != _STATUS_OK:
            return False, f"la sesión no está disponible ({nombre})"
        return True, "sesión válida (AVAILABLE)"

    if not client.access_token:
        return False, "la sesión dejó de autenticar (cookie expirada o revocada)"
    return True, "sesión válida (sin estado de cuenta; se juzga por el token)"


async def _quiet_close(client: Any) -> None:
    """Cierra sin dejar que un fallo al cerrar tape el fallo real."""
    try:
        await client.close()
    except Exception as exc:  # noqa: BLE001
        log.warning("gemini_web.close_failed", error=str(exc)[:150])


# Cómo dice la app web que se acabó la cuota de imagen del día. No hay status
# HTTP, ni cabecera, ni un texto fijo: lo dice en prosa, en el idioma de la
# conversación, y **cambia el verbo entre respuestas**. Las dos capturadas
# contra la instancia real, con horas de diferencia:
#
#   "Hoy no puedo crear más imágenes para ti, pero sí puedo buscar imágenes…"
#   "Lo siento, hoy no puedo generar más imágenes para ti, pero si vuelves
#    mañana podremos crear más."
#
# Por eso es una regex con el verbo abierto y no una lista de frases: la
# primera versión sólo aceptaba "crear" y dejó pasar la de "generar" como si
# fuera un fallo cualquiera, que es volver al reintento cada 2 minutos.
_QUOTA_DIARIA_AGOTADA = re.compile(
    r"no\s+pued[oe]\s+\w*\s*(?:crear|generar|hacer|producir)\s+más\s+im[áa]genes"
    r"|can(?:'t|not)\s+(?:create|generate|make)\s+any\s+more\s+images",
    re.IGNORECASE,
)


def _is_daily_quota(response: Any) -> bool:
    """¿El texto es el aviso de cuota diaria agotada? Ahí no se reintenta sin
    cuenta: no es la degradación de la cuenta sino un tope que vuelve solo."""
    return bool(_QUOTA_DIARIA_AGOTADA.search(getattr(response, "text", "") or ""))


def _seconds_to_utc_midnight() -> int:
    """Cuánto falta para que se reponga el contador diario.

    Medido en el histórico: el 15-09 generó 63 imágenes entre las 23:45 y las
    23:59 UTC y el 16-09 arrancó con 60 más a las 00:00:05. El contador se
    repone a medianoche UTC, así que esa es la espera correcta — no un default
    de dos minutos.
    """
    from datetime import UTC, datetime, timedelta

    ahora = datetime.now(UTC)
    manana = (ahora + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    # Un mínimo por si se cruza justo la medianoche: abrir el circuito 0 s lo
    # dejaría efectivamente cerrado y volveríamos a gastar la llamada.
    return max(60, int((manana - ahora).total_seconds()))


def _require_images(response: Any, uris: list[str]) -> list[str]:
    """Cero imágenes es un FALLO, no un éxito vacío.

    La app web contesta con texto cuando decide no generar —"no puedo editar
    imágenes", un rechazo de contenido, o simplemente prosa—. Devolver eso como
    200 con `data: []` deja al cliente sin imagen y sin error que lo explique, y
    la cadena no salta al siguiente candidato. Se levanta reintentable para que
    el routing haga su trabajo.

    **Acá "imagen" incluye las de la web.** Que una respuesta de sólo imágenes
    web valga o no como éxito es una decisión de POLÍTICA, y vive en el router,
    que es donde se ve si el cliente las pidió (ver
    `_exigir_generadas`). El backend informa lo que pasó; no decide por nadie.

    **La cuota diaria se distingue del resto.** Cuando el texto dice que hoy no
    genera más, el error lleva `retry_after_s` hasta medianoche UTC. Sin eso el
    breaker cae a su default de 120 s y el gateway reintenta cada dos minutos,
    el día entero, un modelo que ya avisó que hasta mañana nada — el mismo punto
    ciego que `routing.yaml` documenta para el 429 de la cuota semanal.
    """
    if uris:
        return uris
    texto = (getattr(response, "text", "") or "").strip()
    detalle = f": respondió texto en vez de imagen ({texto[:120]})" if texto else ""

    if _QUOTA_DIARIA_AGOTADA.search(texto):
        espera = _seconds_to_utc_midnight()
        log.warning("gemini_web.daily_image_quota_exhausted", retry_after_s=espera)
        raise CliproxyRetryableError(
            f"la app web de Gemini agotó su cuota de imágenes del día{detalle}",
            status_code=429,
            retry_after_s=espera,
            # Apaga la GENERACIÓN, no el modelo. La app sigue pudiendo buscar
            # imágenes en internet —es justo lo que ofrece cuando ya no genera,
            # y está medido que funciona— así que apagarlo entero dejaba al
            # gateway sin preguntar en el único estado donde todavía había
            # respuesta. Quien acepte imágenes de la web sigue pasando.
            breaker_scope=SCOPE_GENERATION,
        )

    raise CliproxyRetryableError(
        f"la app web de Gemini no devolvió ninguna imagen{detalle}", status_code=503
    )


@asynccontextmanager
async def _as_temp_files(images: list[InputImage]):
    """Escribe las imágenes a disco y las borra al salir.

    `gemini_webapi` sube archivos por ruta, no bytes. El directorio es temporal
    y se destruye pase lo que pase: son fotos de producto de un cliente y no
    tienen por qué quedar tiradas en /tmp.
    """
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(prefix="proxima-geminiweb-") as tmp:
        paths: list[str] = []
        for index, img in enumerate(images):
            suffix = Path(img.filename).suffix or ".png"
            path = Path(tmp) / f"input_{index}{suffix}"
            path.write_bytes(img.content)
            paths.append(str(path))
        yield paths


def _origin_of(img: Any) -> ImageOrigin:
    """Distingue una imagen GENERADA de una que Gemini encontró en la web.

    `response.images` mezcla las dos clases de `gemini_webapi` y hasta ahora el
    gateway las aplanaba a bytes, perdiendo la única diferencia que importa.
    Medido: con la cuota diaria agotada, pedir "fotos reales de la torre
    Eiffel" devolvió 4 archivos, HTTP 200 y `outcome=ok` — fotografías de banco
    de imágenes servidas como si el modelo las hubiera creado.

    El discriminante es el TIPO, no una heurística sobre el texto: la librería
    tiene `GeneratedImage` y `WebImage`, y sólo la primera trae `image_id`.
    Si la librería cambia y el tipo no se puede importar, se cae del lado
    prudente —`web`— porque equivocarse hacia "generada" es lo que publica una
    foto ajena.
    """
    try:
        from gemini_webapi.types import GeneratedImage
    except ImportError:  # pragma: no cover — versión inesperada de la librería
        log.warning("gemini_web.generated_image_type_missing")
        return ImageOrigin(origin=ORIGIN_WEB, source_url=getattr(img, "url", None))

    if isinstance(img, GeneratedImage):
        # La `url` de una generada apunta al almacenamiento interno de Google y
        # exige la sesión: no identifica ninguna procedencia, así que no se
        # guarda. El título sí, que es como la app etiqueta al generador.
        return ImageOrigin(origin=ORIGIN_GENERATED, title=getattr(img, "title", None) or None)

    return ImageOrigin(
        origin=ORIGIN_WEB,
        source_url=getattr(img, "url", None) or None,
        title=getattr(img, "title", None) or None,
        alt=getattr(img, "alt", None) or None,
    )


async def _as_data_uris(response: Any) -> tuple[list[str], list[ImageOrigin]]:
    """Materializa las imágenes como data URIs, con su procedencia.

    Devuelve las dos listas ALINEADAS por índice. Van juntas y no en dos
    recorridos porque una descarga puede fallar y saltarse un elemento: si las
    procedencias se calcularan aparte, quedarían corridas y cada imagen llevaría
    la etiqueta de otra, que es peor que no tener etiqueta.

    Se usa el `save()` de la librería y no una descarga propia: la URL de Google
    exige la sesión autenticada, que vive dentro del objeto. Bajarla con un
    cliente HTTP limpio devuelve vacío — comprobado, y de la peor forma: un 200
    con `data: []`.

    `full_size=True` porque el objeto apunta por defecto a una versión reducida,
    y una ficha de producto necesita el original.
    """
    import base64
    import tempfile
    from pathlib import Path

    images = response.images or []
    if not images:
        return [], []

    out: list[str] = []
    origins: list[ImageOrigin] = []
    with tempfile.TemporaryDirectory(prefix="proxima-geminiweb-out-") as tmp:
        for index, img in enumerate(images):
            try:
                try:
                    saved = await img.save(path=tmp, filename=f"out_{index}.png", full_size=True)
                except TypeError:
                    # `full_size` sólo lo acepta GeneratedImage; el resto no.
                    saved = await img.save(path=tmp, filename=f"out_{index}.png")
            except Exception as exc:  # noqa: BLE001
                # Una foto de la web la sirve el sitio de origen, no Google, y hay
                # sitios que niegan la imagen cuando se pide con `Referer` de
                # gemini.google.com (403, medido el 2026-10-14). Antes eso tiraba
                # la foto y, si era la única, el pedido fallaba aunque Gemini la
                # hubiera encontrado. Se reintenta como la abriría un navegador.
                data = await _download_plain(getattr(img, "url", "") or "") if _is_web(img) else b""
                if not data:
                    log.warning("gemini_web.image_save_failed", error=str(exc)[:150])
                    continue
                out.append(f"data:{_mime_of(data)};base64,{base64.b64encode(data).decode()}")
                origins.append(_origin_of(img))
                continue
            data = Path(saved).read_bytes()
            if data:
                out.append(f"data:{_mime_of(data)};base64,{base64.b64encode(data).decode()}")
                origins.append(_origin_of(img))

    generadas = sum(1 for o in origins if o.is_generated)
    if generadas != len(origins):
        # Visible en el log aunque nadie mire el campo nuevo: una respuesta con
        # imágenes de la web es un evento que alguien tiene que poder auditar.
        log.info(
            "gemini_web.images_resolved",
            generadas=generadas,
            de_la_web=len(origins) - generadas,
        )
    return out, origins


def _is_web(img: Any) -> bool:
    """Una `WebImage` de la librería: viene de un sitio de terceros, no de Google."""
    return type(img).__name__ == "WebImage"


_DOWNLOAD_HEADERS = {
    "user-agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/154.0 Safari/537.36"
    ),
    "accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}
# Más que esto no es una foto de producto: es un error o un archivo equivocado.
_MAX_IMAGE_BYTES = 25 * 1024 * 1024


async def _download_plain(url: str) -> bytes:
    """Baja una imagen pública con un GET normal. Vacío si no es una imagen."""
    if not url.startswith(("http://", "https://")):
        return b""
    import httpx

    try:
        async with httpx.AsyncClient(
            timeout=20, follow_redirects=True, headers=_DOWNLOAD_HEADERS
        ) as client:
            response = await client.get(url)
    except httpx.HTTPError as exc:
        log.info("gemini_web.plain_download_failed", error=str(exc)[:120])
        return b""
    ctype = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if response.status_code != 200 or not ctype.startswith("image/"):
        log.info(
            "gemini_web.plain_download_failed", status=response.status_code, content_type=ctype
        )
        return b""
    data = response.content
    return data if 0 < len(data) <= _MAX_IMAGE_BYTES else b""


def _mime_of(data: bytes) -> str:
    """Tipo real por los bytes, no por la extensión que le pusimos al guardar.

    Google devuelve JPEG algunas veces y PNG otras. Etiquetar mal un JPEG como
    PNG rompe a quien decodifique el data URI por la cabecera.
    """
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"
