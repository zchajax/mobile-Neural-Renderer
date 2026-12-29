#import <UIKit/UIKit.h>
#import <QuartzCore/CAMetalLayer.h>
#include "platform/ios_bridge.h"

@interface MNRMetalView : UIView
@end

@implementation MNRMetalView
+ (Class)layerClass {
    return [CAMetalLayer class];
}
@end

// Weak proxy breaks the CADisplayLink -> MNRViewController strong retain cycle
@interface MNRDisplayLinkProxy : NSObject
@property (nonatomic, weak) id target;
@property (nonatomic, assign) SEL selector;
- (instancetype)initWithTarget:(id)target selector:(SEL)selector;
- (void)onTick:(CADisplayLink *)link;
@end

@implementation MNRDisplayLinkProxy
- (instancetype)initWithTarget:(id)target selector:(SEL)selector {
    if ((self = [super init])) {
        _target = target;
        _selector = selector;
    }
    return self;
}
- (void)onTick:(CADisplayLink *)link {
    id strongTarget = _target;
    if (strongTarget && [strongTarget respondsToSelector:_selector]) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Warc-performSelector-leaks"
        [strongTarget performSelector:_selector withObject:link];
#pragma clang diagnostic pop
    } else {
        [link invalidate];
    }
}
@end

@interface MNRViewController : UIViewController {
    void *_renderer;
    CADisplayLink *_displayLink;
    BOOL _isBackgrounded;
    int _appliedTargetFps;
}
@end

@implementation MNRViewController

- (void)loadView {
    self.view = [[MNRMetalView alloc] initWithFrame:[[UIScreen mainScreen] bounds]];
    self.view.multipleTouchEnabled = YES;
    self.view.contentScaleFactor = [[UIScreen mainScreen] nativeScale];
}

- (void)viewDidLoad {
    [super viewDidLoad];

    CAMetalLayer *metalLayer = (CAMetalLayer *)self.view.layer;
    CGFloat scale = self.view.contentScaleFactor;
    uint32_t width = (uint32_t)(self.view.bounds.size.width * scale);
    uint32_t height = (uint32_t)(self.view.bounds.size.height * scale);
    metalLayer.drawableSize = CGSizeMake(width, height);

    NSString *resPath = [[NSBundle mainBundle] resourcePath];
    NSString *docPath = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];

    _renderer = mnr_ios_create((__bridge void *)metalLayer, width, height,
                               [resPath UTF8String], [docPath UTF8String]);
    if (!_renderer) {
        self.view.backgroundColor = [UIColor colorWithRed:0.08 green:0.09 blue:0.12 alpha:1.0];
        UILabel *errLabel = [[UILabel alloc] initWithFrame:CGRectInset(self.view.bounds, 32.0, 32.0)];
        errLabel.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
        errLabel.numberOfLines = 0;
        errLabel.textAlignment = NSTextAlignmentCenter;
        errLabel.textColor = [UIColor colorWithRed:0.95 green:0.86 blue:0.86 alpha:1.0];
        errLabel.font = [UIFont systemFontOfSize:16.0 weight:UIFontWeightMedium];
        const char *reason = mnr_ios_get_last_init_error();
        errLabel.text = [NSString stringWithFormat:@"Initialization Failed\n\n%s",
                         reason ? reason : "Unsupported GPU / Metal Tier-2 required."];
        [self.view addSubview:errLabel];
        return;
    }

    MNRDisplayLinkProxy *proxy = [[MNRDisplayLinkProxy alloc] initWithTarget:self selector:@selector(onFrame:)];
    _displayLink = [CADisplayLink displayLinkWithTarget:proxy selector:@selector(onTick:)];
    [_displayLink addToRunLoop:[NSRunLoop mainRunLoop] forMode:NSDefaultRunLoopMode];

    NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
    [nc addObserver:self selector:@selector(onWillResignActive:)
               name:UIApplicationWillResignActiveNotification object:nil];
    [nc addObserver:self selector:@selector(onWillResignActive:)
               name:UIApplicationDidEnterBackgroundNotification object:nil];
    [nc addObserver:self selector:@selector(onDidBecomeActive:)
               name:UIApplicationDidBecomeActiveNotification object:nil];
}

- (void)onWillResignActive:(NSNotification *)note {
    _isBackgrounded = YES;
    _displayLink.paused = YES;
    if (_renderer) {
        // Flush in-flight Metal command buffers before iOS suspends GPU access
        mnr_ios_set_paused(_renderer, 1);
    }
}

- (void)onDidBecomeActive:(NSNotification *)note {
    _isBackgrounded = NO;
    if (_renderer) {
        mnr_ios_set_paused(_renderer, 0);
        _displayLink.paused = NO;
    }
}

- (void)viewDidLayoutSubviews {
    [super viewDidLayoutSubviews];
    if (_renderer && !_isBackgrounded) {
        CGFloat scale = self.view.contentScaleFactor;
        uint32_t width = (uint32_t)(self.view.bounds.size.width * scale);
        uint32_t height = (uint32_t)(self.view.bounds.size.height * scale);
        if (width > 0 && height > 0) {
            ((CAMetalLayer *)self.view.layer).drawableSize = CGSizeMake(width, height);
            mnr_ios_resize(_renderer, width, height);
        }
    }
}

- (void)syncDisplayLinkFps {
    if (!_renderer || !_displayLink) return;
    int targetFps = mnr_ios_get_target_fps(_renderer);
    if (targetFps == _appliedTargetFps) return;
    _appliedTargetFps = targetFps;
    if (@available(iOS 15.0, *)) {
        if (targetFps > 0) {
            float fps = (float)targetFps;
            _displayLink.preferredFrameRateRange = CAFrameRateRangeMake(fps, fps, fps);
        } else {
            _displayLink.preferredFrameRateRange = CAFrameRateRangeDefault;
        }
    } else {
        _displayLink.preferredFramesPerSecond = (targetFps > 0) ? targetFps : 0;
    }
}

- (void)onFrame:(CADisplayLink *)link {
    if (_renderer && !_isBackgrounded) {
        mnr_ios_render_frame(_renderer);
        [self syncDisplayLinkFps];
    }
}

- (void)dispatchTouches:(NSSet<UITouch *> *)touches action:(int)action {
    if (!_renderer || _isBackgrounded) return;
    CGFloat scale = self.view.contentScaleFactor;
    for (UITouch *touch in touches) {
        CGPoint pt = [touch locationInView:self.view];
        uint64_t ptrId = (uint64_t)(__bridge void *)touch;
        mnr_ios_touch_event(_renderer, ptrId, action, (float)(pt.x * scale), (float)(pt.y * scale));
    }
}

- (void)touchesBegan:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    [self dispatchTouches:touches action:0];
}

- (void)touchesMoved:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    [self dispatchTouches:touches action:1];
}

- (void)touchesEnded:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    [self dispatchTouches:touches action:2];
}

- (void)touchesCancelled:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    [self dispatchTouches:touches action:2];
}

- (void)dealloc {
    [[NSNotificationCenter defaultCenter] removeObserver:self];
    [_displayLink invalidate];
    _displayLink = nil;
    if (_renderer) {
        mnr_ios_destroy(_renderer);
        _renderer = nullptr;
    }
}

@end
