"""
El backend de último recurso: la app web de Gemini.

No se prueba contra Google. Lo que importa acá no es que la app web responda
—eso ya se midió a mano— sino que este backend se comporte como un **candidato
de cadena**: que declare lo que no puede hacer con el error que el routing
entiende, que no filtre las fotos del cliente a disco, y que la ausencia de la
dependencia AGPL sea un candidato inservible y no una caída.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from src.modules.backends.base import BackendCapabilityError
from src.modules.backends.gemini_web import MODEL_ID, GeminiWebBackend, _as_temp_files
from src.modules.backends.registry import BackendRegistry
from src.modules.providers.cliproxy.translate import InputImage


class FakeResponse:
    def __init__(self, text: str = "", images: list[Any] | None = None):
        self.text = text
        self.images = images or []


def build(**kw: Any) -> GeminiWebBackend:
    return GeminiWebBackend(secure_1psid="psid", secure_1psidts="psidts", **kw)


# ─── Capacidades ausentes ─────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("nombre", "llamada"),
    [
        ("search", lambda b: b.search([{"role": "user", "content": "x"}], model=MODEL_ID)),
        ("embed", lambda b: b.embed(["x"], model=MODEL_ID)),
    ],
)
async def test_lo_que_no_puede_lo_dice_con_el_error_del_routing(nombre: str, llamada: Any):
    """`BackendCapabilityError` y no un 500: es un candidato mal elegido, no un
    fallo de la petición. La cadena tiene que pasar al siguiente."""
    with pytest.raises(BackendCapabilityError):
        await llamada(build())


@pytest.mark.asyncio
async def test_chat_con_tools_se_rechaza_en_vez_de_ignorarlos():
    """Aceptar `tools` y devolver texto suelto sería peor que fallar: el cliente
    esperaría una decisión del agente y recibiría prosa, sin nada que lo
    explique. Se declara la incapacidad y el routing prueba otro."""
    with pytest.raises(BackendCapabilityError):
        await build().chat(
            [{"role": "user", "content": "x"}],
            tools=[{"type": "function", "function": {"name": "f"}}],
        )


@pytest.mark.asyncio
async def test_image_edit_sin_imagenes_falla_antes_de_salir_a_la_red():
    with pytest.raises(BackendCapabilityError):
        await build().image_edit("x", images=[])


@pytest.mark.asyncio
async def test_sin_la_dependencia_agpl_es_candidato_inservible_no_una_caida(monkeypatch):
    """`gemini_webapi` es opcional. Si no está instalada, el backend debe
    declararse incapaz para que la cadena siga — no reventar la petición."""
    import builtins

    real_import = builtins.__import__

    def sin_gemini(name: str, *args: Any, **kw: Any):
        if name == "gemini_webapi":
            raise ImportError("no module named gemini_webapi")
        return real_import(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", sin_gemini)
    with pytest.raises(BackendCapabilityError, match="no está instalado"):
        await build().image("un cubo")


@pytest.mark.asyncio
async def test_una_cookie_invalida_no_pasa_por_valida(monkeypatch):
    """REGRESIÓN. `init()` de la librería NO levanta con cookies inválidas:
    medido, con dos cookies basura devolvió éxito. Intenta, en orden, su caché
    en disco, las cookies dadas y las del navegador local — y cualquiera de las
    otras dos tapa que las nuestras murieron.

    El daño real no es una petición fallida: es que el chequeo de sesión diría
    "viva" para siempre y el aviso de expiración no llegaría NUNCA. Peor que no
    tener monitor, porque parece que lo hay.

    `access_token` vacío es la señal de que no hubo sesión autenticada.
    """

    class ClienteSinToken:
        access_token = ""

        def __init__(self, *a: Any, **kw: Any):
            pass

        async def init(self, **kw: Any):
            return None  # no levanta: exactamente el comportamiento real

        async def close(self):
            return None

    fake = type(sys)("gemini_webapi")
    fake.GeminiClient = ClienteSinToken
    monkeypatch.setitem(sys.modules, "gemini_webapi", fake)

    alive, detalle = await build().check_session()
    assert alive is False
    assert "no autentica" in detalle


@pytest.mark.asyncio
async def test_una_cookie_valida_si_pasa(monkeypatch):
    """La otra mitad del par: con token, la sesión se declara viva."""

    class ClienteConToken:
        access_token = "at-123"

        def __init__(self, *a: Any, **kw: Any):
            pass

        async def init(self, **kw: Any):
            return None

        async def close(self):
            return None

    fake = type(sys)("gemini_webapi")
    fake.GeminiClient = ClienteConToken
    monkeypatch.setitem(sys.modules, "gemini_webapi", fake)

    alive, _ = await build().check_session()
    assert alive is True


@pytest.mark.asyncio
async def test_la_sonda_no_abre_una_sesion_nueva_en_cada_chequeo():
    """REGRESIÓN, y de las caras. La primera versión forzaba cliente nuevo en
    cada chequeo. Cada `init()` abre una sesión autenticada distinta contra
    Google: medido en el caché de la librería, **11 sesiones en hora y media**
    con la misma cuenta desde un servidor. La cuenta terminó invalidada.

    O sea: la sonda que vigilaba la sesión era la que la mataba. El chequeo
    tiene que reutilizar el cliente vivo y refrescar el estado sobre él.
    """
    inits = 0

    class ClienteVivo:
        access_token = "at-123"
        account_status = type("E", (), {"name": "AVAILABLE"})()

        def __init__(self, *a: Any, **kw: Any):
            nonlocal inits
            inits += 1

        async def init(self, **kw: Any):
            return None

        async def _fetch_user_status(self):
            return None

        async def close(self):
            return None

    backend = build()
    backend._client = ClienteVivo()  # ya hay sesión viva
    inits = 0  # no contar la de arriba

    for _ in range(5):
        alive, _detalle = await backend.check_session()
        assert alive is True

    assert inits == 0, f"abrió {inits} sesiones nuevas; debía reutilizar la viva"


@pytest.mark.asyncio
async def test_una_sesion_muerta_no_pasa_por_viva_aunque_conserve_el_token():
    """REGRESIÓN, y de las que más duelen: el monitor MINTIENDO.

    `access_token` se llena en el `init()` inicial y **no se limpia** cuando
    Google invalida la sesión después. Al reutilizar el cliente vivo —necesario
    para no abrir sesiones nuevas en cada chequeo— mirar el token dejó al
    monitor encadenando 30 chequeos "ok" sobre una cuenta ya muerta, con la
    métrica en 1 y sin un solo aviso.

    Lo que sí refresca `_fetch_user_status()` es `account_status`. Ese decide.
    """

    class Estado:
        name = "UNAUTHENTICATED"

    class ClienteMuertoConToken:
        access_token = "at-viejo-que-nadie-limpio"
        account_status = Estado()

        async def _fetch_user_status(self):
            return None

        async def close(self):
            return None

    backend = build()
    backend._client = ClienteMuertoConToken()

    alive, detalle = await backend.check_session()
    assert alive is False
    assert "UNAUTHENTICATED" in detalle


@pytest.mark.asyncio
async def test_solo_available_cuenta_como_sesion_util():
    """`TOS_PENDING`, `ACCOUNT_REJECTED`, `LOCATION_REJECTED`… cada uno es un
    motivo distinto para no poder trabajar, y ninguno se arregla reintentando.
    Sólo `AVAILABLE` significa que la sesión sirve."""

    class ClienteConEstado:
        access_token = "at"

        def __init__(self, nombre: str):
            self.account_status = type("E", (), {"name": nombre})()

        async def _fetch_user_status(self):
            return None

        async def close(self):
            return None

    for nombre, esperado in [
        ("AVAILABLE", True),
        ("TOS_PENDING", False),
        ("ACCOUNT_REJECTED", False),
        ("ACCESS_TEMPORARILY_UNAVAILABLE", False),
    ]:
        backend = build()
        backend._client = ClienteConEstado(nombre)
        alive, _ = await backend.check_session()
        assert alive is esperado, nombre


@pytest.mark.asyncio
async def test_si_la_sesion_viva_pierde_el_token_se_declara_muerta():
    """Reutilizar el cliente no puede significar dar por buena una sesión que
    murió: `_fetch_user_status()` la refresca y `access_token` decide."""

    class ClienteQueMuere:
        """Sin `account_status`: obliga a caer al respaldo por token."""

        account_status = None

        def __init__(self):
            self.access_token = "at-123"

        async def _fetch_user_status(self):
            self.access_token = ""  # Google la invalidó

        async def close(self):
            return None

    backend = build()
    backend._client = ClienteQueMuere()

    alive, detalle = await backend.check_session()
    assert alive is False
    assert "dejó de autenticar" in detalle


@pytest.mark.asyncio
async def test_el_fallo_de_auth_saca_el_backend_de_la_cadena_por_horas(monkeypatch):
    """Una cookie muerta NO se cura sola: necesita que alguien abra el navegador.

    Reintentar mientras tanto no sólo pierde tiempo — cada intento abre una
    sesión nueva contra Google, y ese churn fue lo que invalidó la cuenta la
    primera vez. El error tiene que llevar una espera larga para que el routing
    abra el circuito, en vez de dejar que el contador de fallos (que en imagen
    nunca se llena) lo reintente en cada petición.
    """
    from src.modules.backends.gemini_web import AUTH_FAILURE_COOLDOWN_S
    from src.modules.providers.cliproxy.errors import CliproxyTransportError

    class ClienteSinToken:
        access_token = ""

        def __init__(self, *a: Any, **kw: Any):
            pass

        async def init(self, **kw: Any):
            return None

        async def close(self):
            return None

    fake = type(sys)("gemini_webapi")
    fake.GeminiClient = ClienteSinToken
    monkeypatch.setitem(sys.modules, "gemini_webapi", fake)

    with pytest.raises(CliproxyTransportError) as exc:
        await build().image("un cubo")
    assert exc.value.retry_after_s == AUTH_FAILURE_COOLDOWN_S
    assert AUTH_FAILURE_COOLDOWN_S >= 3600, "una espera corta reabriría el churn"


# ─── Datos del cliente ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_las_fotos_se_borran_del_disco_al_terminar():
    """La librería sube archivos por ruta, así que hay que escribirlas. Son
    fotos de producto de un cliente: no pueden quedar en /tmp después."""
    imgs = [InputImage(content=b"\x89PNG-A", filename="producto.png")]
    async with _as_temp_files(imgs) as paths:
        assert len(paths) == 1
        dentro = Path(paths[0])
        assert dentro.read_bytes() == b"\x89PNG-A"
    assert not dentro.exists()
    assert not dentro.parent.exists()


# ─── Ruteo ────────────────────────────────────────────────────────────────────


def test_el_prefijo_lo_manda_a_su_backend_y_se_le_quita():
    """Mismo contrato que `ollama/`: el backend recibe el id sin prefijo."""
    cloud, web = object(), object()
    reg = BackendRegistry(cloud=cloud, gemini_web=web)  # type: ignore[arg-type]

    resuelto = reg.resolve("geminiweb/nano-banana-web")
    assert resuelto is not None
    assert resuelto.backend is web
    assert resuelto.model == "nano-banana-web"


def test_sin_backend_configurado_el_candidato_se_salta():
    """Apagado por defecto. Un candidato que no se puede servir devuelve None y
    el routing pasa al siguiente, en vez de fallar la petición entera."""
    reg = BackendRegistry(cloud=object())  # type: ignore[arg-type]
    assert reg.resolve("geminiweb/nano-banana-web") is None
    assert reg.gemini_web_available is False


def test_no_se_come_los_modelos_de_los_otros_backends():
    """Regresión: el prefijo nuevo no debe capturar nada que no le toque."""
    cloud, local, web = object(), object(), object()
    reg = BackendRegistry(cloud=cloud, local=local, gemini_web=web)  # type: ignore[arg-type]

    assert reg.resolve("gpt-image-2").backend is cloud  # type: ignore[union-attr]
    assert reg.resolve("ollama/qwen2.5:7b").backend is local  # type: ignore[union-attr]


def test_la_edicion_lidera_con_lo_verificado_y_deja_la_cookie_al_final():
    """En `image_edit` hay una foto de producto que preservar, y eso manda.

    `gpt-image-2` es el único verificado conservando la identidad del producto;
    la app web lo reinterpretó. Una imagen barata que no es del producto que
    vendés no sirve de nada, así que acá la fidelidad gana al costo. Si algún
    día esto cambia, que sea una decisión y no un descuido.
    """
    from src.modules.routing.config import load_routing

    cadena = load_routing().candidates("image_edit")
    assert cadena[0] == "gpt-image-2", cadena
    assert cadena[-1] == "geminiweb/nano-banana-web", cadena


def test_la_generacion_prefiere_lo_gratis_y_reserva_la_cuota_medida():
    """En `image` (texto -> imagen) NO hay producto que preservar, así que la
    fidelidad deja de decidir y decide el costo.

    `gpt-image-2` va último aquí por costo de oportunidad, no por calidad: su
    ventana de 5 h se comparte con el texto de todo el gateway, y vale más en
    `image_edit`. Antes de llegar a él se gastan las dos fuentes que no la
    tocan.
    """
    from src.modules.routing.config import load_routing

    cadena = load_routing().candidates("image")
    assert cadena[-1] == "gpt-image-2", cadena
    assert cadena.index("geminiweb/nano-banana-web") < cadena.index("gpt-image-2"), cadena


# ─── Cuota diaria de imagen ───────────────────────────────────────────────────


def test_la_cuota_diaria_agotada_abre_el_circuito_hasta_medianoche():
    """Medido en producción: la app web no devuelve un 429 ni una cabecera —
    dice en prosa "Hoy no puedo crear más imágenes para ti". Sin `retry_after_s`
    el breaker caía a su default de 120 s y el gateway reintentaba cada dos
    minutos, el día entero, un modelo que ya avisó que hasta mañana nada."""
    from datetime import UTC, datetime

    from src.modules.backends.gemini_web import _require_images
    from src.modules.providers.cliproxy.errors import CliproxyRetryableError

    class Respuesta:
        text = "Hoy no puedo crear más imágenes para ti, pero sí puedo buscar imágenes en la web."

    with pytest.raises(CliproxyRetryableError) as exc:
        _require_images(Respuesta(), [])

    assert exc.value.status_code == 429
    espera = exc.value.retry_after_s
    assert espera is not None

    # La espera tiene que terminar en la medianoche UTC de hoy, no antes.
    ahora = datetime.now(UTC)
    faltan_hoy = 24 * 3600 - (ahora.hour * 3600 + ahora.minute * 60 + ahora.second)
    assert abs(espera - faltan_hoy) <= 120


def test_otro_texto_sin_imagen_sigue_siendo_un_503_corto():
    """El desvío es sólo para la cuota. Un rechazo de contenido o prosa suelta
    puede resolverse al siguiente intento, y sacar el modelo hasta mañana por
    eso sería tirar el último recurso de la cadena por un fallo puntual."""
    from src.modules.backends.gemini_web import _require_images
    from src.modules.providers.cliproxy.errors import CliproxyRetryableError

    class Respuesta:
        text = "No puedo ayudarte con esa solicitud."

    with pytest.raises(CliproxyRetryableError) as exc:
        _require_images(Respuesta(), [])

    assert exc.value.status_code == 503
    assert exc.value.retry_after_s is None


@pytest.mark.parametrize(
    "texto",
    [
        # Las dos capturadas contra la instancia real, con horas de diferencia.
        # El verbo cambia entre respuestas: la primera versión del detector sólo
        # aceptaba "crear" y dejó pasar la de "generar".
        "Hoy no puedo crear más imágenes para ti, pero sí puedo buscar imágenes en la web.",
        "Lo siento, hoy no puedo generar más imágenes para ti, pero si vuelves mañana "
        "podremos crear más.",
        "I can't create any more images today.",
    ],
)
def test_se_reconoce_la_cuota_diaria_diga_crear_o_generar(texto: str):
    from src.modules.backends.gemini_web import _require_images
    from src.modules.providers.cliproxy.errors import CliproxyRetryableError

    class Respuesta:
        pass

    respuesta = Respuesta()
    respuesta.text = texto  # type: ignore[attr-defined]

    with pytest.raises(CliproxyRetryableError) as exc:
        _require_images(respuesta, [])
    assert exc.value.status_code == 429
    assert exc.value.retry_after_s


# ─── Distinción generada / encontrada en la web ───────────────────────────────


def test_una_imagen_generada_y_una_de_la_web_no_se_etiquetan_igual():
    """El discriminante es el TIPO de la librería, no una heurística. Antes
    `_as_data_uris` aplanaba las dos clases a bytes y la diferencia moría ahí:
    medido, 4 fotos de banco de imágenes salieron como generación exitosa."""
    from gemini_webapi.types import GeneratedImage, WebImage

    from src.modules.backends.gemini_web import _origin_of

    generada = GeneratedImage(url="https://lh3.googleusercontent.com/x", title="Imagen", alt="")
    web = WebImage(url="https://ejemplo.com/foto.jpg", title="Torre Eiffel", alt="una foto")

    assert _origin_of(generada).is_generated
    # La url interna de una generada no identifica procedencia: no se guarda.
    assert _origin_of(generada).source_url is None

    o = _origin_of(web)
    assert not o.is_generated
    assert o.source_url == "https://ejemplo.com/foto.jpg"
    assert o.title == "Torre Eiffel"
    assert o.alt == "una foto"


def test_ante_la_duda_se_etiqueta_como_web():
    """Equivocarse hacia "generada" publica una foto ajena; equivocarse hacia
    "web" sólo pierde una imagen. El default va del lado que no hace daño."""
    from src.modules.backends.gemini_web import _origin_of

    class AlgoRaro:
        url = "https://ejemplo.com/x.jpg"
        title = "?"
        alt = ""

    assert not _origin_of(AlgoRaro()).is_generated


def test_la_cuota_diaria_apaga_la_generacion_y_no_el_modelo():
    """El apagón tiene que ser de la CAPACIDAD, no del modelo: la app web sigue
    pudiendo buscar imágenes en internet con la cuota de generación agotada —
    medido— y apagarla entera dejaba al gateway sin preguntar justo ahí."""
    from src.modules.backends.gemini_web import _require_images
    from src.modules.providers.cliproxy.errors import CliproxyRetryableError
    from src.modules.routing.breaker import SCOPE_GENERATION

    class Respuesta:
        text = "Hoy no puedo crear más imágenes para ti."

    with pytest.raises(CliproxyRetryableError) as exc:
        _require_images(Respuesta(), [])

    assert exc.value.breaker_scope == SCOPE_GENERATION


def test_un_fallo_cualquiera_no_lleva_alcance():
    """Sin alcance el circuito se abre global, que es el default correcto."""
    from src.modules.backends.gemini_web import _require_images
    from src.modules.providers.cliproxy.errors import CliproxyRetryableError

    class Respuesta:
        text = "No puedo ayudarte con esa solicitud."

    with pytest.raises(CliproxyRetryableError) as exc:
        _require_images(Respuesta(), [])
    assert exc.value.breaker_scope is None


@pytest.mark.asyncio
async def test_las_llamadas_a_la_app_web_van_en_fila():
    """El cliente de la librería es uno compartido, y al vencerse una espera
    hace `close()` de ese cliente: rompía las búsquedas que iban en paralelo y
    armaba una cascada de timeouts (2026-10-07). Nunca dos a la vez."""
    import asyncio

    en_curso = 0
    maximo = 0

    class Cliente:
        async def generate_content(self, prompt, files=None):
            nonlocal en_curso, maximo
            en_curso += 1
            maximo = max(maximo, en_curso)
            await asyncio.sleep(0.01)
            en_curso -= 1
            return prompt

    backend = build()
    backend._client = Cliente()
    resultados = await asyncio.gather(*(backend._generate(f"p{i}") for i in range(5)))

    assert resultados == [f"p{i}" for i in range(5)]
    assert maximo == 1


# ─── Fallback sin cuenta (desde el 2026-10-12) ────────────────────────────────
#
# La cuenta logueada empezó a contestar "solo soy un modelo de lenguaje" en vez
# de mostrar fotos; la app sin sesión sigue buscándolas. Lo que se fija acá: que
# el reintento sin cuenta ocurra cuando corresponde y sólo entonces, y que jamás
# termine usando la sesión de la persona.


class WebImage:
    """Mismo nombre de clase que la de la librería: es lo que mira `_is_web`."""

    def __init__(self, url: str = "https://fabricante.test/foto.jpg", falla: bool = False):
        self.url = url
        self.title = "[Image 1]"
        self.alt = "foto oficial"
        self._falla = falla

    async def save(self, path: str, filename: str, **_: Any) -> str:
        if self._falla:
            raise RuntimeError("Error downloading image: 403")
        destino = Path(path) / filename
        destino.write_bytes(b"\xff\xd8\xff" + b"jpeg")
        return str(destino)


def con_respuestas(backend: GeminiWebBackend, cuenta: FakeResponse, invitado: FakeResponse | None):
    llamadas: dict[str, int] = {"cuenta": 0, "invitado": 0}

    async def generar_cuenta(prompt: str, *, files: list[str] | None = None) -> FakeResponse:
        llamadas["cuenta"] += 1
        return cuenta

    async def generar_invitado(prompt: str) -> FakeResponse:
        llamadas["invitado"] += 1
        assert invitado is not None, "no debía intentarse sin cuenta"
        return invitado

    backend._generate = generar_cuenta  # type: ignore[method-assign]
    backend._generate_guest = generar_invitado  # type: ignore[method-assign]
    return llamadas


@pytest.mark.asyncio
async def test_si_la_cuenta_solo_contesta_texto_se_busca_sin_cuenta():
    backend = build()
    llamadas = con_respuestas(
        backend,
        cuenta=FakeResponse(text="Solo soy un modelo de lenguaje, así que no puedo ayudarte."),
        invitado=FakeResponse(images=[WebImage()]),
    )
    result = await backend.image("Muéstrame la foto oficial del producto X")

    assert llamadas == {"cuenta": 1, "invitado": 1}
    assert len(result.images) == 1
    # Sin cuenta sólo hay fotos de la web, y se etiquetan como tales.
    assert result.image_origins[0].origin == "web"
    assert result.image_origins[0].source_url == "https://fabricante.test/foto.jpg"


@pytest.mark.asyncio
async def test_la_cuota_diaria_no_dispara_el_intento_sin_cuenta():
    from src.modules.providers.cliproxy.errors import CliproxyRetryableError

    backend = build()
    llamadas = con_respuestas(
        backend,
        cuenta=FakeResponse(text="Hoy no puedo crear más imágenes para ti."),
        invitado=None,
    )
    with pytest.raises(CliproxyRetryableError) as exc:
        await backend.image("un gato")
    assert exc.value.status_code == 429
    assert llamadas["invitado"] == 0


@pytest.mark.asyncio
async def test_con_imagenes_de_la_cuenta_no_se_intenta_sin_cuenta():
    backend = build()
    llamadas = con_respuestas(backend, cuenta=FakeResponse(images=[WebImage()]), invitado=None)
    await backend.image("foto del producto")
    assert llamadas == {"cuenta": 1, "invitado": 0}


@pytest.mark.asyncio
async def test_el_fallback_se_puede_apagar():
    from src.modules.providers.cliproxy.errors import CliproxyRetryableError

    backend = build(guest_fallback=False)
    llamadas = con_respuestas(backend, cuenta=FakeResponse(text="no puedo"), invitado=None)
    with pytest.raises(CliproxyRetryableError):
        await backend.image("foto")
    assert llamadas["invitado"] == 0


@pytest.mark.asyncio
async def test_si_sin_cuenta_tampoco_hay_imagen_el_error_es_el_de_siempre():
    from src.modules.providers.cliproxy.errors import CliproxyRetryableError

    backend = build()
    con_respuestas(
        backend, cuenta=FakeResponse(text="no puedo"), invitado=FakeResponse(text="nada")
    )
    with pytest.raises(CliproxyRetryableError) as exc:
        await backend.image("foto")
    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_el_cliente_sin_cuenta_nunca_usa_navegador_ni_cache_y_se_descarta_si_autentica(
    monkeypatch,
):
    """Sin cookies, la librería probaría el caché de la cuenta y las cookies de
    Chrome antes que invitado. Durante el init se le niegan las dos fuentes; y
    si aun así quedara autenticada, el cliente se descarta."""
    import importlib

    gat = importlib.import_module("gemini_webapi.utils.get_access_token")
    vistos: dict[str, Any] = {}

    class Estado:
        def __init__(self, nombre: str):
            self.name = nombre

    def cliente_con(nombre: str):
        class Cliente:
            account_status = Estado(nombre)

            async def init(self, **_: Any) -> None:
                vistos["navegador"] = gat.load_browser_cookies()
                vistos["cache"] = list(gat._get_cookie_cache_dir().glob("*"))

            async def close(self) -> None:
                vistos["cerrado"] = True

        return Cliente

    import gemini_webapi

    originales = (gat.load_browser_cookies, gat._get_cookie_cache_dir)

    monkeypatch.setattr(gemini_webapi, "GeminiClient", cliente_con("UNAUTHENTICATED"))
    backend = build()
    guest = await backend._ensure_guest()
    assert guest is backend._guest
    assert vistos["navegador"] == {} and vistos["cache"] == []
    # Lo parcheado vuelve a su lugar: el cliente con cuenta sigue igual que antes.
    assert (gat.load_browser_cookies, gat._get_cookie_cache_dir) == originales

    monkeypatch.setattr(gemini_webapi, "GeminiClient", cliente_con("AVAILABLE"))
    otro = build()
    with pytest.raises(BackendCapabilityError):
        await otro._ensure_guest()
    assert otro._guest is None and vistos["cerrado"] is True


@pytest.mark.asyncio
async def test_una_foto_que_da_403_se_baja_como_lo_haria_un_navegador(monkeypatch):
    from src.modules.backends import gemini_web

    pedidas: list[str] = []

    async def bajar(url: str) -> bytes:
        pedidas.append(url)
        return b"\x89PNG..."

    monkeypatch.setattr(gemini_web, "_download_plain", bajar)
    uris, origins = await gemini_web._as_data_uris(FakeResponse(images=[WebImage(falla=True)]))

    assert pedidas == ["https://fabricante.test/foto.jpg"]
    assert len(uris) == 1 and uris[0].startswith("data:image/png;base64,")
    assert origins[0].origin == "web"


@pytest.mark.asyncio
async def test_si_tampoco_baja_la_foto_se_descarta_como_antes(monkeypatch):
    from src.modules.backends import gemini_web

    async def nada(url: str) -> bytes:
        return b""

    monkeypatch.setattr(gemini_web, "_download_plain", nada)
    uris, origins = await gemini_web._as_data_uris(FakeResponse(images=[WebImage(falla=True)]))
    assert uris == [] and origins == []
